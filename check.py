import torch, sys, subprocess
print("PyTorch version :", torch.__version__)
print("CUDA available  :", torch.cuda.is_available())
print("CUDA device count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("Current device  :", torch.cuda.current_device())
    print("Device name     :", torch.cuda.get_device_name(0))
else:
    print("无 CUDA 可用，请检查驱动与 PyTorch 版本")