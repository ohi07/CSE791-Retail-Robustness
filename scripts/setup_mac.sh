#!/usr/bin/env bash
# Run from the repository root on an Apple Silicon Mac.
set -euo pipefail
if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "Native Apple Silicon macOS Terminal required." >&2
  exit 1
fi
if ! command -v python3.11 >/dev/null 2>&1; then
  echo "Install Python 3.11: brew install python@3.11 (or official python.org installer)." >&2
  exit 1
fi
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision
python -m pip install numpy pillow pandas matplotlib scikit-learn datasets huggingface_hub
python src/check_device_mac.py
printf '\nMac environment ready. Activate later: source .venv/bin/activate\n'
