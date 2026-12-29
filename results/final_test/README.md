# Frozen held-out test results (29 December 2026)

The final test stage evaluated the nine frozen validation-selected conservative MPS checkpoints without training. The held-out original source test partition consists of 54 images (six per each of nine SKUs); there are 10 conditions per model, for 4,860 predictions and 90 condition metrics.

Verification: archive CRC passed; evaluation config matches the committed freeze; all nine frozen checkpoint and config hashes match the uploaded strict archive; per-run and combined predictions/metrics agree; all 90 accuracy and macro-F1 metrics were independently recalculated from predictions; each condition uses exactly the same 54 reserved image identities. The local evaluator reported physical image and checkpoint verification. Product images and weights are kept privately.

## Main outcomes

Accuracy, mean ± sample SD across three fixed seeds (percentage points):

| Condition | Basic | Generic | Targeted |
| --- | ---: | ---: | ---: |
| Clean | 94.44 ± 1.85 | 88.27 ± 4.66 | 90.12 ± 1.07 |
| Severe blur | 71.60 ± 10.20 | 77.16 ± 1.07 | 85.19 ± 3.21 |
| Severe low light | 91.98 ± 3.85 | 88.89 ± 3.21 | 92.59 ± 0.00 |
| Severe occlusion | 83.95 ± 15.08 | 87.04 ± 8.49 | 87.65 ± 5.95 |

Primary endpoint: targeted minus generic severe-blur accuracy = +8.02 percentage points (positive in all three matched seeds: +7.41, +11.11, +5.56 pp). The targeted minus basic difference is +13.58 pp. Mean accuracy over all nine corrupted conditions is 88.20% basic, 87.38% generic and 89.78% targeted. Clean accuracy is highest for basic. These results are descriptive, not a claim of statistical significance or population-wide superiority. Same test images recur across seeds and conditions; seed SD is not a confidence interval. The small product sample and residual capture-session/near-duplicate risk constrain generalization.

See summary.csv and paired_severe_blur.csv; test_metrics.csv and test_predictions.csv preserve full recorded data. The old validation results remain separate. No more test-based model selection or tuning is planned.
