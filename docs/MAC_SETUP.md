# Running CSE791 Retail Robustness on an Apple Silicon Mac

This guide supports **M1 Pro / MPS** without replacing the archived Windows/CUDA training script or its nine-run results.

## 1. Clone and install

Open Terminal and verify a native Apple Silicon environment:

```bash
uname -m
sw_vers -productVersion
xcode-select --install  # only if developer command line tools are missing
```

Use a current macOS release. Recent PyTorch MPS versions (e.g., PyTorch 2.15) require **macOS 15 or newer**. Check https://docs.pytorch.org/docs/main/notes/mps.html for your installed release. A native Python 3.11 environment is recommended.

```bash
brew install python@3.11  # skip if python3.11 is already installed
mkdir -p ~/Research && cd ~/Research
git clone https://github.com/ohi07/CSE791-Retail-Robustness.git
cd CSE791-Retail-Robustness
bash scripts/setup_mac.sh
source .venv/bin/activate
python src/check_device_mac.py
```

The device check should report `MPS available: True` and a successful tensor operation. `CUDA available: False` is normal on a Mac.

## 2. Restore the original cleaned pilot dataset

**The repository does not include original product images**. The manifests, audit metadata and results are not a replacement for the images.

Preferred: privately transfer the existing folder `D:\\CSE791\\Products10K\\local_pilot_clean` from the Windows desktop to `~/Research/CSE791-Retail-Robustness/local_pilot_clean` on your Mac. It must contain `audit.json`, `manifest.csv` and `images/` with **427 training, 105 validation and 54 reserved test images** from 9 classes.

You may archive the directory on Windows (PowerShell):

```powershell
cd D:\CSE791\Products10K
tar -czf D:\CSE791\local_pilot_clean.tar.gz local_pilot_clean
```

Then copy the archive via a private channel and extract inside the Mac repository root:

```bash
tar -xzf ~/Downloads/local_pilot_clean.tar.gz
python src/verify_pilot.py
```

If the desktop dataset is inaccessible, `src/extract_selected_skus.py` and `src/fix_pilot_duplicates.py` can rebuild a candidate dataset from the Nyris-hosted Products-10K source. This may require substantial bandwidth and **must be independently audited**; the hosted content may have changed.

```bash
python src/extract_selected_skus.py --selection dataset_metadata/selected_skus_pilot.csv --output local_pilot
python src/fix_pilot_duplicates.py --source local_pilot
python src/fix_pilot_duplicates.py --source local_pilot --apply
python src/verify_pilot.py
```

Use the same audit and original-source-test isolation rules. A rebuilt dataset is **not automatically an exact reproduction** of the earlier image hashes and split.

## 3. Smoke-test MPS training (no final test)

```bash
source .venv/bin/activate
python src/train_pilot_mac.py \
  --data local_pilot_clean \
  --policy basic \
  --epochs 1 --batch-size 4 --workers 0 \
  --seed 2030 --out results_mac_smoke
```

The Mac-specific training source is based on `src/train_pilot.py`, with device selection changed to **CUDA → MPS → CPU**, a separate default output directory, and the device recorded in run metadata. The 54-image official test split is **not evaluated** unless `--final-test` is passed explicitly.

For additional experiments, use a new seed and a separate output directory. Start with batch size 8 on a 16 GB M1 Pro, reduce to 4 if memory pressure occurs:

```bash
python src/train_pilot_mac.py --data local_pilot_clean --policy targeted \
  --epochs 8 --batch-size 8 --workers 0 --seed 2030 --out results_mac
```

The original recorded results used RTX 4090 with batch size 16. Different hardware, batch sizes, numerical kernels and possibly dependency versions can change metrics. Do **not** mix these results into the nine-run average without a documented comparison.

## Troubleshooting

- `MPS available: False`: check `uname -m`, `sw_vers`, native Python, and current PyTorch MPS requirements.
- `No module named torch`: activate `.venv`.
- `Expected audit.json and manifest.csv`: the source images and cleaned audit folder have not been restored.
- `Image missing`: check `local_pilot_clean/images/{split}/{SKU}/*.jpg`.
- MPS OOM: reduce `--batch-size` to 4 and keep `--workers 0`.
- Unsupported MPS operation: optionally try `PYTORCH_ENABLE_MPS_FALLBACK=1` before running the Python process; expect a speed penalty.
- Pretrained model download fails: check internet access. A `--no-pretrained` run is only a **software smoke test**, not comparable research evidence.

**Priority under a deadline:** verify the Mac and dataset, run a single short smoke test, then focus on any genuinely missing research work; do not repeat all nine historical runs without a reason.

Source links: [PyTorch MPS backend](https://docs.pytorch.org/docs/main/notes/mps.html), [PyTorch installation](https://docs.pytorch.org/get-started/locally/).
