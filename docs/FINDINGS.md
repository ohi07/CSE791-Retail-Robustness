# What changed when the photographs degraded?

The strongest result was under severe blur. Targeted classified **138 of 162** presentations correctly, Generic **125**, and Basic **116**. The primary difference is 13 / 162, or **8.02 percentage points**, computed before rounding. Each seed reused the same 54 photos. The counts describe repeated decisions on nine products.

![Accuracy across test conditions](../figures/test_accuracy.svg)

## Test results

Each cell gives **accuracy in percent / macro F1** averaged across seeds 2030, 2031 and 2032. Macro F1 gives each SKU equal weight. The [summary CSV](../results/analysis/test_summary.csv) includes sample standard deviations across seeds. These measure run variability.

| Condition | Basic | Generic | Targeted |
| --- | ---: | ---: | ---: |
| Clean  | 94.44 / 0.943 | 88.27 / 0.877 | 90.12 / 0.899 |
| Blur 1 | 92.59 / 0.923 | 90.12 / 0.896 | 91.98 / 0.917 |
| Blur 2 | 85.19 / 0.841 | 85.80 / 0.842 | 90.12 / 0.897 |
| Blur 3 | 71.60 / 0.692 | 77.16 / 0.749 | 85.19 / 0.847 |
| Low light 1 | 93.21 / 0.930 | 89.51 / 0.890 | 88.89 / 0.885 |
| Low light 2 | 90.12 / 0.895 | 91.36 / 0.911 | 91.98 / 0.916 |
| Low light 3 | 91.98 / 0.914 | 88.89 / 0.884 | 92.59 / 0.922 |
| Occlusion 1 | 93.21 / 0.931 | 89.51 / 0.890 | 89.51 / 0.891 |
| Occlusion 2 | 91.98 / 0.913 | 87.04 / 0.860 | 90.12 / 0.896 |
| Occlusion 3 | 83.95 / 0.836 | 87.04 / 0.857 | 87.65 / 0.869 |

![Test macro F1 as a percentage](../figures/test_macro_f1.svg)

Basic led on clean images and at mild blur. Targeted led from moderate blur onward. At severe low light, Targeted exceeded Generic by 3.70 points and Basic by 0.62. Under severe occlusion, Targeted made just one more correct decision than Generic. Synthetic brightness reduction and gray patches capture only part of what happens in a real shop.

## Paired severe blur comparison

| Seed | Basic correct | Generic correct | Targeted correct | Only Generic correct vs Targeted | Only Targeted correct vs Generic | Gap in points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2030 | 35 | 41 | 45 | 2 | 6 | +7.41 |
| 2031 | 36 | 42 | 48 | 0 | 6 | +11.11 |
| 2032 | 45 | 42 | 45 | 5 | 8 | +5.56 |

Across seeds, Targeted corrected 20 Generic errors and missed seven decisions Generic got right. On clear photographs Basic correctly classified 153 presentations and Targeted 146. The preferred policy therefore depends on the conditions expected at use.

![Correct predictions per SKU under severe blur](../figures/test_products.svg)

The net improvement over Generic came from SKUs 2885 (+7), 7378 (+3), 2937 (+2) and 8627 (+1). The remaining five tied on totals. Excluding 2885 descriptively leaves six additional correct decisions in 144 presentations, or 4.17 points. The primary analysis includes all nine SKUs. The small class sample and possible overlap between related views limit generalization.

## Results and logs

* [Test predictions](../results/final_test/test_predictions.csv) and [90 condition scores](../results/final_test/test_metrics.csv) include the selected epoch and seed.
* [Paired outcomes](../results/analysis/paired_outcomes.csv) count both correct, both wrong and disagreements for Generic and Targeted.
* [SKU metrics](../results/analysis/sku_metrics.csv) give correct counts, predicted counts and F1 for each product. [Confusions](../results/analysis/confusions.csv) list only observed errors by true and predicted SKU.
* [Training history](../results/analysis/training_history.csv) includes loss, accuracy and macro F1 at each epoch. [Validation scores](../results/analysis/validation.csv) cover 22 runs including the smoke check. Both files use fractions for accuracy and macro F1. Filter by protocol before comparing.
* [Work log](PROGRESS_LOG.md) links the original logs. [Environment instructions](ENVIRONMENTS.md) explain how to rebuild the figures and tables from the saved records.

## Earlier validation experiments

The CUDA pilot used 105 validation photos for selection and reporting. Its severe blur margin was 12.06 points over Generic. The Mac replication used one seed on that split. The strict Mac experiment used 100 validation photos for checkpoint selection. Only the strict experiment supplied the final test scores.

[CUDA summary](../results/summary_all_severities.csv) · [Mac replication](../results/apple_mps_2030/) · [Strict validation](../results/apple_mps_strict/) · [Frozen test](../results/final_test/)

![Earlier CUDA validation blur curve](../figures/blur_severity_curve.png)
![Earlier CUDA validation comparison](../figures/severe_degradation_comparison.png)
