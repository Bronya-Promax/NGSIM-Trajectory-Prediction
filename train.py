import os
import math
import random
import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")

TRAIN_CSV = "trajectories-0750am-0805am.csv"
EXTRA_TEST_CSVS = ["trajectories-0805am-0820am.csv", ]

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# window
HIST_LEN = 15
PRED_LEN = 25
DOWNSAMPLE = 2

# neighbor graph
K_METERS = 25.0
MAX_AGENTS = 32

# model
D_MODEL = 128
N_HEADS = 8
N_LAYERS = 6
DROPOUT = 0.1

# train
BATCH_SIZE = 32
EPOCHS = 20
LR = 1e-3
NUM_WORKERS = 0
SAVE_DIR = "checkpoints_time_split"
PLOT_DIR = "plots"

# metrics
EGO_ONLY_METRIC = False   # False: all visible agents; True: ego only
N_PLOT_SAMPLES = 12       # how many test samples to plot

# units: confirmed feet -> meters
FT2M = 0.3048


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sinusoidal_pe(T: int, d_model: int, device: torch.device) -> torch.Tensor:
    pe = torch.zeros(T, d_model, device=device)
    pos = torch.arange(0, T, device=device).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d_model, 2, device=device).float() * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


def masked_mse(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    diff2 = ((pred - gt) ** 2).sum(-1)  # [B,T,N]
    denom = mask.sum().clamp(min=1).float()
    return (diff2 * mask.float()).sum() / denom


def ade_fde(pred_xy: torch.Tensor, gt_xy: torch.Tensor, mask: torch.Tensor) -> Tuple[float, float]:
    dist = torch.sqrt(torch.clamp(((pred_xy - gt_xy) ** 2).sum(-1), min=0.0))  # [B,T,N]
    denom = mask.sum().clamp(min=1).float()
    ade = (dist * mask.float()).sum() / denom

    last = dist[:, -1, :]
    last_mask = mask[:, -1, :]
    denom2 = last_mask.sum().clamp(min=1).float()
    fde = (last * last_mask.float()).sum() / denom2
    return ade.item(), fde.item()


def time_split_with_vehicle_lock(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    f_min = int(pd.to_numeric(df["Frame_ID"], errors="coerce").min())
    f_max = int(pd.to_numeric(df["Frame_ID"], errors="coerce").max())
    span = f_max - f_min + 1

    test_start = f_min + int(0.80 * span)     # (>) test
    trainval_span = test_start - f_min + 1
    val_start = f_min + int(0.80 * trainval_span)  # (>) val within train+val

    f = pd.to_numeric(df["Frame_ID"], errors="coerce").astype(int).to_numpy()
    split = np.full(len(df), "train", dtype=object)
    split[(f > val_start) & (f <= test_start)] = "val"
    split[f > test_start] = "test"

    df = df.copy()
    df["split"] = split

    g = df.groupby("Vehicle_ID")["split"].nunique()
    cross_ids = set(g[g > 1].index.tolist())
    if cross_ids:
        df.loc[df["Vehicle_ID"].isin(cross_ids), "split"] = "train"

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    print(f"[Frame_ID] min={f_min}, max={f_max}, span={span}")
    print(f"[Time split] val_start≈{val_start}, test_start≈{test_start} (vehicle-lock applied)")
    print(f"[Split rows] train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    print(f"[Vehicle leakage locked] moved_to_train={len(cross_ids)} vehicles")

    return train_df, val_df, test_df


# =========================
# Dataset
# =========================
@dataclass
class DSConfig:
    hist_len: int = 15
    pred_len: int = 25
    downsample: int = 2
    k_meters: float = 25.0
    max_agents: int = 32
    stride: int = 1


class WindowDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cfg: DSConfig):
        self.cfg = cfg

        rename_map = {
            "v_Length": "v_length",
            "V_Length": "v_length",
            "v_length": "v_length",
            "v_Width": "v_width",
            "V_Width": "v_width",
            "v_Width": "v_width",
            "VehicleID": "Vehicle_ID",
            "FrameID": "Frame_ID",
            "vClass": "v_Class",
            "vVel": "v_Vel",
        }
        df = df.rename(columns={c: rename_map.get(c, c) for c in df.columns})

        for c in ["Vehicle_ID", "Frame_ID", "Local_X", "Local_Y"]:
            if c not in df.columns:
                raise ValueError(f"CSV缺少列: {c}")

        # numeric
        for c in ["Vehicle_ID", "Frame_ID", "Local_X", "Local_Y", "v_length", "v_width", "v_Vel", "v_Class"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna(subset=["Vehicle_ID", "Frame_ID", "Local_X", "Local_Y"]).copy()

        if "v_length" not in df.columns:
            df["v_length"] = 0.0
        if "v_width" not in df.columns:
            df["v_width"] = 0.0
        if "v_Vel" not in df.columns:
            df["v_Vel"] = 0.0
        if "v_Class" not in df.columns:
            df["v_Class"] = 0

        # feet -> meters
        for c in ["Local_X", "Local_Y", "v_length", "v_width", "v_Vel"]:
            df[c] = df[c].astype(float) * FT2M

        # downsample
        if cfg.downsample > 1:
            base = int(df["Frame_ID"].min())
            keep = ((df["Frame_ID"].astype(int) - base) % cfg.downsample) == 0
            df = df[keep].reset_index(drop=True)

        # tau mapping
        df["tau"] = df["v_Class"].fillna(0).astype(int)
        uniq_tau = sorted(df["tau"].unique().tolist())
        tau_map = {t: i for i, t in enumerate(uniq_tau)}
        df["tau"] = df["tau"].map(tau_map).astype(int)
        self.tau_vocab = len(uniq_tau) + 8

        self.df = df.reset_index(drop=True)

        # lookup
        self.by_fv: Dict[Tuple[int, int], Tuple[float, float, float, float, float, int]] = {}
        self.frame_index: Dict[int, List[Tuple[int, float, float]]] = {}

        for r in self.df.itertuples(index=False):
            vid = int(r.Vehicle_ID)
            fid = int(r.Frame_ID)
            x = float(r.Local_X)
            y = float(r.Local_Y)
            l = float(r.v_length) if not np.isnan(r.v_length) else 0.0
            w = float(r.v_width) if not np.isnan(r.v_width) else 0.0
            v = float(r.v_Vel) if not np.isnan(r.v_Vel) else 0.0
            tau = int(r.tau)
            self.by_fv[(fid, vid)] = (x, y, l, w, v, tau)
            self.frame_index.setdefault(fid, []).append((vid, x, y))

        self.items = self._build_windows()
        if not self.items:
            raise RuntimeError("没有构建出样本窗口：检查Frame连续性/downsample/hist+pred设置。")

    def _build_windows(self):
        cfg = self.cfg
        L = cfg.hist_len + cfg.pred_len
        step = cfg.downsample
        items = []
        for vid, gv in self.df.groupby("Vehicle_ID", sort=False):
            gv = gv.sort_values("Frame_ID")
            fids = gv["Frame_ID"].astype(int).to_numpy()
            if len(fids) < L:
                continue
            for s in range(0, len(fids) - L + 1, cfg.stride):
                window = fids[s:s + L]
                if np.all(np.diff(window) == step):
                    hist_f = window[:cfg.hist_len]
                    fut_f = window[cfg.hist_len:]
                    anchor = int(hist_f[-1])
                    items.append((int(vid), anchor, hist_f, fut_f))
        return items

    def __len__(self):
        return len(self.items)

    def _select_neighbors(self, anchor_fid: int, ego_vid: int):
        cfg = self.cfg
        key = (anchor_fid, ego_vid)
        if key not in self.by_fv:
            return [ego_vid]
        ex, ey, *_ = self.by_fv[key]

        cand = []
        for vid, x, y in self.frame_index.get(anchor_fid, []):
            if vid == ego_vid:
                continue
            d = math.hypot(x - ex, y - ey)
            if d <= cfg.k_meters:
                cand.append((d, vid))
        cand.sort(key=lambda z: z[0])
        neigh = [vid for _, vid in cand[: cfg.max_agents - 1]]
        return [ego_vid] + neigh

    def __getitem__(self, idx: int):
        cfg = self.cfg
        ego_vid, anchor_fid, hist_fids, fut_fids = self.items[idx]

        agent_ids = self._select_neighbors(anchor_fid, ego_vid)
        agent_ids = (agent_ids + [-1] * cfg.max_agents)[: cfg.max_agents]

        Th, Tp, N = cfg.hist_len, cfg.pred_len, cfg.max_agents
        hist_feat_abs = np.zeros((Th, N, 6), dtype=np.float32)
        hist_pres = np.zeros((Th, N), dtype=np.bool_)
        fut_xy_abs = np.zeros((Tp, N, 2), dtype=np.float32)
        fut_pres = np.zeros((Tp, N), dtype=np.bool_)

        for ti, fid in enumerate(hist_fids):
            fid = int(fid)
            for ai, vid in enumerate(agent_ids):
                if vid < 0:
                    continue
                key = (fid, int(vid))
                if key in self.by_fv:
                    x, y, l, w, v, tau = self.by_fv[key]
                    hist_feat_abs[ti, ai, :] = np.array([x, y, l, w, v, float(tau)], dtype=np.float32)
                    hist_pres[ti, ai] = True

        last_obs_xy = hist_feat_abs[-1, :, :2].copy()  # abs
        for ai in range(N):
            if not hist_pres[-1, ai]:
                last_obs_xy[ai, :] = 0.0

        for ti, fid in enumerate(fut_fids):
            fid = int(fid)
            for ai, vid in enumerate(agent_ids):
                if vid < 0:
                    continue
                key = (fid, int(vid))
                if key in self.by_fv:
                    x, y, *_ = self.by_fv[key]
                    fut_xy_abs[ti, ai, :] = np.array([x, y], dtype=np.float32)
                    fut_pres[ti, ai] = True

        # center hist xy w.r.t per-agent last obs
        hist_feat = hist_feat_abs.copy()
        for ti in range(Th):
            for ai in range(N):
                if hist_pres[ti, ai]:
                    hist_feat[ti, ai, 0] -= last_obs_xy[ai, 0]
                    hist_feat[ti, ai, 1] -= last_obs_xy[ai, 1]
                else:
                    hist_feat[ti, ai, 0] = 0.0
                    hist_feat[ti, ai, 1] = 0.0

        # target dxy
        gt_dxy = fut_xy_abs - last_obs_xy[None, :, :]
        gt_dxy[~fut_pres] = 0.0

        tgt_in = np.zeros((Tp, N, 2), dtype=np.float32)
        if Tp > 1:
            tgt_in[1:] = gt_dxy[:-1]
        tgt_in[~fut_pres] = 0.0

        # adjacency from abs positions
        A = np.zeros((Th, N, N), dtype=np.bool_)
        k2 = cfg.k_meters ** 2
        for ti in range(Th):
            valid = hist_pres[ti]
            if valid.sum() == 0:
                continue
            for i in range(N):
                if valid[i]:
                    A[ti, i, i] = True
            xy = hist_feat_abs[ti, :, :2]
            for i in range(N):
                if not valid[i]:
                    continue
                for j in range(N):
                    if not valid[j]:
                        continue
                    dx = xy[i, 0] - xy[j, 0]
                    dy = xy[i, 1] - xy[j, 1]
                    if (dx * dx + dy * dy) <= k2:
                        A[ti, i, j] = True

        return {
            "hist_feat": torch.from_numpy(hist_feat),
            "hist_pres": torch.from_numpy(hist_pres),
            "spatial_A": torch.from_numpy(A),
            "tgt_in": torch.from_numpy(tgt_in),
            "gt_dxy": torch.from_numpy(gt_dxy),
            "fut_pres": torch.from_numpy(fut_pres),
            "last_obs_xy": torch.from_numpy(last_obs_xy),
        }


def collate_fn(batch):
    return {k: torch.stack([b[k] for b in batch], dim=0) for k in batch[0].keys()}


# =========================
# Model
# =========================
class SeparableConvFFN(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        pad = kernel_size // 2
        self.dw = nn.Conv1d(d_model, d_model, kernel_size, padding=pad, groups=d_model)
        self.pw = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.drop = nn.Dropout(dropout)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, N, D = x.shape
        y = x.permute(0, 2, 3, 1).contiguous().reshape(B * N, D, T)
        y = self.dw(y)
        y = self.act(y)
        y = self.pw(y)
        y = self.drop(y)
        y = y.reshape(B, N, D, T).permute(0, 3, 1, 2).contiguous()
        return y


class SpatialMHA(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.dk = d_model // n_heads
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.o = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, A: torch.Tensor, pres: torch.Tensor) -> torch.Tensor:
        B, T, N, D = x.shape
        xt = x.reshape(B * T, N, D)
        q = self.q(xt).view(B * T, N, self.h, self.dk).transpose(1, 2)
        k = self.k(xt).view(B * T, N, self.h, self.dk).transpose(1, 2)
        v = self.v(xt).view(B * T, N, self.h, self.dk).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dk)
        A_bt = A.reshape(B * T, N, N).unsqueeze(1)
        scores = scores.masked_fill(~A_bt, -1e9)

        pres_bt = pres.reshape(B * T, N)
        scores = scores.masked_fill((~pres_bt).unsqueeze(1).unsqueeze(2), -1e9)

        attn = F.softmax(scores, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0, posinf=0.0, neginf=0.0)
        attn = self.drop(attn)

        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B * T, N, D)
        out = self.o(out).view(B, T, N, D)
        return out * pres.unsqueeze(-1).float()


class TemporalMHA(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.dk = d_model // n_heads
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.o = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pres: torch.Tensor, causal_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, N, D = x.shape
        xn = x.permute(0, 2, 1, 3).contiguous().reshape(B * N, T, D)

        q = self.q(xn).view(B * N, T, self.h, self.dk).transpose(1, 2)
        k = self.k(xn).view(B * N, T, self.h, self.dk).transpose(1, 2)
        v = self.v(xn).view(B * N, T, self.h, self.dk).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dk)

        pres_bn = pres.permute(0, 2, 1).contiguous().reshape(B * N, T)
        scores = scores.masked_fill((~pres_bn).unsqueeze(1).unsqueeze(2), -1e9)

        if causal_mask is not None:
            scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), -1e9)

        attn = F.softmax(scores, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0, posinf=0.0, neginf=0.0)
        attn = self.drop(attn)

        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B * N, T, D)
        out = self.o(out).view(B, N, T, D).permute(0, 2, 1, 3).contiguous()
        return out * pres.unsqueeze(-1).float()


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.s_attn = SpatialMHA(d_model, n_heads, dropout)
        self.t_attn = TemporalMHA(d_model, n_heads, dropout)
        self.fuse = nn.Linear(2 * d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = SeparableConvFFN(d_model, 3, dropout)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, A: torch.Tensor, pres: torch.Tensor) -> torch.Tensor:
        xs = self.s_attn(x, A, pres)
        xt = self.t_attn(x, pres, None)
        fused = self.fuse(torch.cat([xs, xt], dim=-1))
        x = self.norm1(x + self.drop(fused))
        x = self.norm2(x + self.drop(self.ffn(x)))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.self_attn = TemporalMHA(d_model, n_heads, dropout)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SeparableConvFFN(d_model, 3, dropout)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, tgt: torch.Tensor, tgt_pres: torch.Tensor,
                memory: torch.Tensor, mem_pres: torch.Tensor,
                causal_mask: torch.Tensor) -> torch.Tensor:
        x = self.self_attn(tgt, tgt_pres, causal_mask)
        tgt = self.norm1(tgt + self.drop(x))

        B, Tt, N, D = tgt.shape
        Th = memory.shape[1]

        tgt_flat = tgt.permute(0, 2, 1, 3).contiguous().reshape(B * N, Tt, D)
        mem_flat = memory.permute(0, 2, 1, 3).contiguous().reshape(B * N, Th, D)

        mem_pres_bn = mem_pres.permute(0, 2, 1).contiguous().reshape(B * N, Th)
        key_padding_mask = ~mem_pres_bn

        all_pad = key_padding_mask.all(dim=1)
        if all_pad.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_pad] = False
            mem_flat = mem_flat.clone()
            mem_flat[all_pad] = 0.0

        ca_out, _ = self.cross_attn(tgt_flat, mem_flat, mem_flat, key_padding_mask=key_padding_mask)
        ca_out = torch.nan_to_num(ca_out, nan=0.0, posinf=0.0, neginf=0.0)
        ca_out = ca_out.reshape(B, N, Tt, D).permute(0, 2, 1, 3).contiguous()

        tgt = self.norm2(tgt + self.drop(ca_out))
        tgt = self.norm3(tgt + self.drop(self.ffn(tgt)))
        return tgt


class STTransformer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_layers: int, dropout: float, tau_vocab: int):
        super().__init__()
        self.tau_emb = nn.Embedding(tau_vocab, d_model // 8)
        self.in_proj = nn.Linear(5 + (d_model // 8), d_model)

        self.enc_layers = nn.ModuleList([EncoderLayer(d_model, n_heads, dropout) for _ in range(n_layers)])

        self.tgt_proj = nn.Linear(2, d_model)
        self.dec_layers = nn.ModuleList([DecoderLayer(d_model, n_heads, dropout) for _ in range(n_layers)])

        self.out_proj = nn.Linear(d_model, 2)
        self.drop = nn.Dropout(dropout)

    def forward(self, hist_feat, hist_pres, spatial_A, tgt_in, fut_pres):
        device = hist_feat.device
        Tp = tgt_in.shape[1]

        xy_lwv = hist_feat[..., :5]
        tau = hist_feat[..., 5].long().clamp(min=0)
        tau_e = self.tau_emb(tau)
        x_in = torch.cat([xy_lwv, tau_e], dim=-1)

        mem = self.drop(self.in_proj(x_in)) * hist_pres.unsqueeze(-1).float()
        for layer in self.enc_layers:
            mem = layer(mem, spatial_A, hist_pres)

        pe = sinusoidal_pe(Tp, mem.shape[-1], device).unsqueeze(0).unsqueeze(2)
        tgt = self.drop(self.tgt_proj(tgt_in) + pe) * fut_pres.unsqueeze(-1).float()

        causal = torch.triu(torch.ones(Tp, Tp, device=device, dtype=torch.bool), diagonal=1)

        out = tgt
        for layer in self.dec_layers:
            out = layer(out, fut_pres, mem, hist_pres, causal)

        return self.out_proj(out)  # dxy


# =========================
# Plotting
# =========================
def save_plots(model: nn.Module, dataset: WindowDataset, out_dir: str, device: torch.device, n_samples: int = 12):
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    model.eval()

    pick = list(range(len(dataset)))
    random.shuffle(pick)
    pick = pick[: min(n_samples, len(pick))]

    for k, idx in enumerate(pick, start=1):
        sample = dataset[idx]
        hist_feat = sample["hist_feat"].unsqueeze(0).to(device)      # [1,Th,N,6] (centered)
        hist_pres = sample["hist_pres"].unsqueeze(0).to(device)
        spatial_A = sample["spatial_A"].unsqueeze(0).to(device)
        tgt_in = sample["tgt_in"].unsqueeze(0).to(device)
        fut_pres = sample["fut_pres"].unsqueeze(0).to(device)
        last_obs_xy = sample["last_obs_xy"].to(device)               # [N,2]
        gt_dxy = sample["gt_dxy"].to(device)

        with torch.no_grad():
            pred_dxy = model(hist_feat, hist_pres, spatial_A, tgt_in, fut_pres)[0].cpu()  # [Tp,N,2]

        # restore abs for ego only plot
        pred_abs = pred_dxy + last_obs_xy.cpu().unsqueeze(0)
        gt_abs = gt_dxy.cpu() + last_obs_xy.cpu().unsqueeze(0)

        # history abs restore for ego:
        # hist_feat is centered, so abs = centered + last_obs_xy
        hist_centered = sample["hist_feat"][:, 0, :2]  # ego, centered
        hist_abs = hist_centered + sample["last_obs_xy"][0:1, :].repeat(hist_centered.shape[0], 1)

        ego_pred = pred_abs[:, 0, :].numpy()
        ego_gt = gt_abs[:, 0, :].numpy()
        ego_hist = hist_abs.numpy()

        plt.figure()
        plt.plot(ego_hist[:, 0], ego_hist[:, 1], marker="o", linestyle="--", label="History")
        plt.plot(ego_gt[:, 0], ego_gt[:, 1], marker="o", linestyle="-", label="GT")
        plt.plot(ego_pred[:, 0], ego_pred[:, 1], marker="x", linestyle="-", label="Pred")
        plt.title(f"Ego Trajectory Sample #{idx}")
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"traj_{k:02d}_idx{idx}.png"), dpi=160)
        plt.close()


# =========================
# Eval helpers
# =========================
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, ego_only: bool):
    model.eval()
    losses, ades, fdes = [], [], []
    for batch in loader:
        hist_feat = batch["hist_feat"].to(device)
        hist_pres = batch["hist_pres"].to(device)
        spatial_A = batch["spatial_A"].to(device)
        tgt_in = batch["tgt_in"].to(device)
        gt_dxy = batch["gt_dxy"].to(device)
        fut_pres = batch["fut_pres"].to(device)
        last_obs_xy = batch["last_obs_xy"].to(device)  # [B,N,2]

        pred_dxy = model(hist_feat, hist_pres, spatial_A, tgt_in, fut_pres)

        if ego_only:
            mask = fut_pres[:, :, 0:1]
            loss = masked_mse(pred_dxy[:, :, 0:1], gt_dxy[:, :, 0:1], mask)

            pred_abs = pred_dxy[:, :, 0:1] + last_obs_xy[:, None, 0:1, :]
            gt_abs = gt_dxy[:, :, 0:1] + last_obs_xy[:, None, 0:1, :]

            ade, fde = ade_fde(pred_abs, gt_abs, mask)
        else:
            loss = masked_mse(pred_dxy, gt_dxy, fut_pres)

            pred_abs = pred_dxy + last_obs_xy.unsqueeze(1)
            gt_abs = gt_dxy + last_obs_xy.unsqueeze(1)

            ade, fde = ade_fde(pred_abs, gt_abs, fut_pres)

        losses.append(loss.item())
        ades.append(ade)
        fdes.append(fde)

    return {"loss": float(np.mean(losses)), "ADE": float(np.mean(ades)), "FDE": float(np.mean(fdes))}


def build_loader(df: pd.DataFrame, cfg: DSConfig, shuffle: bool) -> Tuple[WindowDataset, DataLoader]:
    ds = WindowDataset(df, cfg)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=NUM_WORKERS,
                    collate_fn=collate_fn, drop_last=shuffle)
    return ds, dl


def run_train_and_eval(train_csv: str):
    set_seed(SEED)
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    train_path = os.path.join(base_dir, train_csv)
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"找不到训练CSV：{train_path}")

    df = pd.read_csv(train_path)
    for c in ["Vehicle_ID", "Frame_ID", "Local_X", "Local_Y"]:
        if c not in df.columns:
            raise ValueError(f"训练CSV缺少列: {c}")

    train_df, val_df, test_df = time_split_with_vehicle_lock(df)

    cfg = DSConfig(HIST_LEN, PRED_LEN, DOWNSAMPLE, K_METERS, MAX_AGENTS, stride=1)

    train_ds, train_dl = build_loader(train_df, cfg, shuffle=True)
    val_ds, val_dl = (None, None)
    test_ds, test_dl = (None, None)

    if len(val_df) > 0:
        val_ds, val_dl = build_loader(val_df, cfg, shuffle=False)
    if len(test_df) > 0:
        test_ds, test_dl = build_loader(test_df, cfg, shuffle=False)

    print(f"[Samples] train={len(train_ds)}"
          + (f", val={len(val_ds)}" if val_ds else ", val=0")
          + (f", test={len(test_ds)}" if test_ds else ", test=0"))

    model = STTransformer(D_MODEL, N_HEADS, N_LAYERS, DROPOUT, tau_vocab=train_ds.tau_vocab).to(DEVICE)
    optim = torch.optim.Adam(model.parameters(), lr=LR)

    best_val = float("inf")
    best_path = os.path.join(SAVE_DIR, "best.pt")
    log_path = os.path.join(SAVE_DIR, "train_log.csv")

    logs = []

    print(f"Device={DEVICE}")
    print(f"hist={HIST_LEN} pred={PRED_LEN} downsample={DOWNSAMPLE} k={K_METERS}m max_agents={MAX_AGENTS}")

    for ep in range(1, EPOCHS + 1):
        model.train()
        ep_losses = []
        for batch in train_dl:
            hist_feat = batch["hist_feat"].to(DEVICE)
            hist_pres = batch["hist_pres"].to(DEVICE)
            spatial_A = batch["spatial_A"].to(DEVICE)
            tgt_in = batch["tgt_in"].to(DEVICE)
            gt_dxy = batch["gt_dxy"].to(DEVICE)
            fut_pres = batch["fut_pres"].to(DEVICE)

            pred_dxy = model(hist_feat, hist_pres, spatial_A, tgt_in, fut_pres)
            loss = masked_mse(pred_dxy, gt_dxy, fut_pres)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            ep_losses.append(loss.item())

        train_loss = float(np.mean(ep_losses)) if ep_losses else 0.0

        if val_dl is not None:
            val_m = evaluate(model, val_dl, DEVICE, EGO_ONLY_METRIC)
            print(f"[Epoch {ep:03d}] train_loss={train_loss:.4f} | "
                  f"val_loss={val_m['loss']:.4f} | val_ADE={val_m['ADE']:.4f} | val_FDE={val_m['FDE']:.4f}")
            logs.append({"epoch": ep, "train_loss": train_loss, **{f"val_{k}": v for k, v in val_m.items()}})

            if val_m["loss"] < best_val:
                best_val = val_m["loss"]
                torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, best_path)
        else:
            print(f"[Epoch {ep:03d}] train_loss={train_loss:.4f}")
            logs.append({"epoch": ep, "train_loss": train_loss})
            torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, best_path)

        pd.DataFrame(logs).to_csv(log_path, index=False)

    # load best and test
    ckpt = torch.load(best_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model"])

    if test_dl is not None:
        test_m = evaluate(model, test_dl, DEVICE, EGO_ONLY_METRIC)
        print(f"[TEST same-file] loss={test_m['loss']:.4f} | ADE={test_m['ADE']:.4f} | FDE={test_m['FDE']:.4f}")

        # save plots
        save_plots(model, test_ds, PLOT_DIR, DEVICE, n_samples=N_PLOT_SAMPLES)

        with open(os.path.join(SAVE_DIR, "test_same_file_metrics.txt"), "w", encoding="utf-8") as f:
            f.write(str(test_m) + "\n")
    else:
        print("[TEST same-file] test split empty after vehicle-lock; no plots generated.")

    return model, ckpt, cfg


@torch.no_grad()
def evaluate_on_new_csv(model: nn.Module, cfg: DSConfig, csv_file: str, out_tag: str):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base_dir, csv_file)
    if not os.path.exists(path):
        print(f"[Extra test] file not found: {csv_file} (skip)")
        return

    df = pd.read_csv(path)
    for c in ["Vehicle_ID", "Frame_ID", "Local_X", "Local_Y"]:
        if c not in df.columns:
            print(f"[Extra test] {csv_file} missing col: {c} (skip)")
            return

    ds = WindowDataset(df, cfg)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, collate_fn=collate_fn)

    m = evaluate(model, dl, DEVICE, EGO_ONLY_METRIC)
    print(f"[TEST {out_tag}] loss={m['loss']:.4f} | ADE={m['ADE']:.4f} | FDE={m['FDE']:.4f}")

    with open(os.path.join(SAVE_DIR, f"test_{out_tag}_metrics.txt"), "w", encoding="utf-8") as f:
        f.write(str(m) + "\n")

    # plots for this external test
    out_dir = os.path.join(PLOT_DIR, f"test_{out_tag}")
    save_plots(model, ds, out_dir, DEVICE, n_samples=min(N_PLOT_SAMPLES, 12))


def main():
    model, ckpt, cfg = run_train_and_eval(TRAIN_CSV)

    # extra tests on other time segments
    for extra in EXTRA_TEST_CSVS:
        tag = os.path.splitext(extra)[0].replace("trajectories-", "")
        evaluate_on_new_csv(model, cfg, extra, out_tag=tag)


if __name__ == "__main__":
    main()
