# NGSIM 车辆轨迹预测（ST-Transformer）

基于 **Spatial-Temporal Transformer** 的车辆轨迹预测模型，在 NGSIM US-101 高速数据上进行训练与评估。

## 功能特性

- **时空 Transformer**：空间注意力（车辆间交互）+ 时间注意力（时序依赖）编码器，自回归解码器输出未来轨迹
- **时间分割 + 车辆锁定**：按 Frame_ID 划分 train/val/test，跨分割出现的车辆强制归入 train，避免数据泄漏
- **多智能体建模**：每个样本以目标车辆为中心，聚合半径 25m 内的最多 32 辆邻居车辆
- **完整评估**：ADE / FDE 指标，支持同文件测试集与跨文件（不同时间段）泛化测试
- **自动绘图**：训练完成后保存历史/真实/预测轨迹对比图到 `plots/`

## 环境要求

- Python 3.9+
- PyTorch（CUDA 可选，自动检测）
- pandas, numpy, matplotlib

```bash
pip install torch pandas numpy matplotlib
```

## 快速开始

将 NGSIM 轨迹 CSV 放在脚本同级目录，直接运行：

```bash
python train.py
```

默认配置（文件顶部可改）：

| 参数 | 默认值 |
|---|---|
| 训练数据 | `trajectories-0750am-0805am.csv` |
| 额外测试 | `trajectories-0820am-0835am.csv`（可选，缺失则跳过） |
| 历史/预测帧 | 15 / 25（10Hz 数据，对应 1.5s / 2.5s） |
| 下采样 | 2（等效 5Hz） |
| 邻居半径 | 25m，最多 32 车 |
| 模型 | d_model=128, 8 heads, 6 layers |
| Epochs | 20，batch 32，Adam lr=1e-3 |

训练产物：

- `checkpoints_time_split/best.pt` — 最佳模型权重
- `checkpoints_time_split/train_log.csv` — 训练日志
- `checkpoints_time_split/test_*.txt` — 测试指标
- `plots/traj_XX_idx*.png` — 轨迹可视化

## 数据说明

数据集为 NGSIM 项目 **US-101 高速公路**（California）三个时间段的车辆轨迹：

- 07:50–08:05（高峰前）
- 08:05–08:20（高峰）
- 08:20–08:35（高峰后）

> 注意：原始数据（约 2GB）体积过大未纳入本仓库。
> 请在 [NGSIM 官网](https://ops.fhwa.dot.gov/trafficanalysistools/ngsim.htm) 下载 US-101 轨迹数据，
> 解压后把每个时间段的 `trajectories-*.csv` 放在脚本同级目录。
> 原始数据单位为英尺，脚本会自动换算为米。

## 目录结构

```
.
├── train.py                  # 训练 + 评估 + 可视化（入口）
├── check.py                  # CUDA 环境检查
├── .gitignore
└── README.md

（本地文件，不入库）
├── Data/                     # NGSIM 官方原始下载
├── trajectories-*.csv        # 训练用轨迹数据
├── checkpoints_time_split/   # 模型权重与日志
└── archive/                  # 旧版代码归档
```
