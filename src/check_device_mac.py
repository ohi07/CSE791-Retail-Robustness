"""Check whether PyTorch can run a small computation on Apple Metal (MPS)."""
import platform
import subprocess
import sys

import torch
import torchvision

print("System:", platform.platform())
print("Architecture:", platform.machine())
print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())
print("MPS built:", torch.backends.mps.is_built())
print("MPS available:", torch.backends.mps.is_available())
if platform.system() == "Darwin":
    print("macOS:", subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip())
if platform.machine() != "arm64":
    print("WARNING: Python is not running natively on Apple Silicon (arm64).")
if torch.backends.mps.is_available():
    x = torch.rand(128, 128, device="mps")
    y = x @ x
    torch.mps.synchronize()
    print("MPS tensor operation OK:", tuple(y.shape))
else:
    print("No usable MPS backend. Confirm native arm64, macOS compatibility, and torch installation.")
