# Running the retail experiments

Use a fresh clone for a new experiment. To inspect the published results without downloading images or training models, install Matplotlib in a Python environment and run `python src/report_results.py` from the repository root. The script reads the committed predictions and histories, checks accuracy and macro F1 against all 90 test rows, and rebuilds [the analysis tables](../results/analysis) and three SVG figures. Run with Python assertions enabled.

## Recorded environments

| Setting | Windows workstation | Apple Silicon laptop |
| --- | --- | --- |
| Device | RTX 4090, CUDA 12.8 wheel | M1 Pro, macOS 26.5.1 arm64, MPS |
| Python | 3.13.0 | 3.11.18 |
| PyTorch / torchvision | 2.11.0+cu128 / 0.26.0+cu128 | 2.16.0 / 0.29.2 |
| Main training | 8 epochs, batch 16 | 8 epochs, batch 8 |
| Seeds | 2026, 2027, 2028 | 2030 for replication, 2030, 2031, 2032 for strict |
| Data | 427 train, 105 validation | 427/105 replication, 404/100 strict |
| Evaluation | Validation | Validation and frozen strict test |

Recorded versions come from [CUDA](../results/basic/seed_2026/config.json) and [MPS](../results/apple_mps_strict/basic/seed_2030/config.json) run files. The commands below target those builds. Other dependencies were not locked. Record resolved versions for each new run. Changing hardware, seeds, batch size and split together prevents attributing a score change to the GPU.

### Windows PowerShell

Install Python 3.13 and a compatible NVIDIA driver. From the clone root run the following in one session.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python src/check_gpu.py
python -m pip freeze > .venv/packages.txt
```

### Apple Silicon terminal

Install Python 3.11 and use a native arm64 terminal. The [setup script](../scripts/setup_mac.sh) installs available packages. For the recorded versions use these commands instead.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.16.0 torchvision==0.29.2
python -m pip install -r requirements.txt
python src/check_device_mac.py
python -m pip freeze > .venv/packages.txt
```

Check that the chosen accelerator is available. If a recorded build is unavailable, document the replacement and treat the run as a replication.

## Prepare images on either machine

Review the [dataset terms and provenance](DATA_ETHICS.md). Run extraction once in an empty working directory at the root of the clone.

```text
python src/extract_selected_skus.py --selection dataset_metadata/selected_skus_pilot.csv --output local_pilot
```

The original extraction stopped with an audit warning. Inspect local_pilot/audit.json and duplicate_audit.csv. The documented repair covers conflicting labels 8227 and 8631 and two further duplicate exclusions. Investigate any different findings before proceeding.

```text
python src/fix_pilot_duplicates.py --source local_pilot --output local_pilot_clean
python src/fix_pilot_duplicates.py --source local_pilot --output local_pilot_clean --apply
python src/verify_pilot.py
```

Confirm 427 training, 105 validation and 54 test images and a passing audit. Keep the test partition separate.

## CUDA validation runs

```powershell
foreach ($seed in 2026,2027,2028) {
  foreach ($policy in 'basic','generic','targeted') {
    python -u src/train_pilot.py --data local_pilot_clean --policy $policy --epochs 8 --batch-size 16 --workers 0 --seed $seed --out .venv/replay_cuda
    if ($LASTEXITCODE -ne 0) { throw "Training failed" }
  }
}
```

## MPS validation runs

The smoke check used Basic for one epoch at batch four. The clean replication used all three policies for seed 2030. The strict run uses the committed [pair decisions](../dataset_metadata/near_duplicate_audit/pair_decisions.csv). Check the preview against the [strict protocol](STRICT_PILOT.md) before applying it.

```bash
python src/prepare_strict_pilot.py
```

After confirming 404 training, 100 validation and 54 test images, run in a fresh shell with the environment activated.

```bash
(
  set -e
  python src/prepare_strict_pilot.py --apply
  python src/train_pilot_mac.py --data local_pilot_clean --policy basic --seed 2030 --epochs 1 --batch-size 4 --workers 0 --out .venv/replay_smoke
  for policy in basic generic targeted; do
    caffeinate -i python -u src/train_pilot_mac.py --data local_pilot_clean --policy "$policy" --epochs 8 --batch-size 8 --workers 0 --seed 2030 --out .venv/replay_clean
    for seed in 2030 2031 2032; do
      caffeinate -i python -u src/train_pilot_mac.py --data local_pilot_strict --policy "$policy" --epochs 8 --batch-size 8 --workers 0 --seed "$seed" --out .venv/replay_strict
    done
  done
)
```

These examples write disposable runs under .venv to keep them separate from published data. Back up any needed outputs before removing the environment. The [original test protocol](FINAL_TEST_PROTOCOL.md) depends on the original private checkpoints and their recorded hashes. A fresh training run does not recreate those identities. For the reported test, use the archived [predictions](../results/final_test/test_predictions.csv) and report script.
