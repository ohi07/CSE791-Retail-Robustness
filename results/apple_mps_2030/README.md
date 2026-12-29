# Apple Silicon supplementary validation experiments

Three 8-epoch EfficientNet-B0 runs (seed 2030, batch size 8, MPS, PyTorch 2.16.0, pretrained). These are separate from the original nine CUDA runs and are not held-out test results. The one-epoch smoke test is in the sibling apple_mps_smoke directory. Model checkpoints and product images are retained privately. Logs are sanitized to omit machine-specific absolute paths.

| Condition | Basic | Generic | Targeted |
| --- | ---: | ---: | ---: |
| Clean accuracy (%) | 93.33 | 96.19 | 93.33 |
| Severe blur | 54.29 | 70.48 | 85.71 |
| Severe low light | 91.43 | 92.38 | 90.48 |
| Severe occlusion | 72.38 | 81.90 | 79.05 |
| Mean nine corrupted conditions | 82.22 | 87.72 | 89.84 |

The uploaded archive passed CRC verification; 586/586 recorded dataset identities matched the archived manifest; all 30 recorded condition accuracy and macro-F1 metrics agreed with predictions. The actual product images were not in the archive. The user's subsequent local hash verification reported zero mismatches. Near-duplicate screening identified potential cross-split leakage; see the separate strict sensitivity protocol. No official test predictions are included.
