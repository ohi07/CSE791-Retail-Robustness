# Research work log

## 29 December 2026 | Apple Silicon and final evaluation

| Stage | Work completed | Evidence |
| --- | --- | --- |
| Environment | Checked native arm64 Python and a tensor operation on MPS | [Both setups](ENVIRONMENTS.md) |
| S2 to S4 | Audited 734 images, removed 148 records and verified 586 retained images | [Cleaning logs](../results/apple_mps_2030/logs/) |
| S5 | Checked one Basic epoch, batch four, seed 2030 | [Smoke run](../results/apple_mps_smoke/basic/seed_2030/) |
| S6 | Compared three policies on 105 validation images | [MPS replication](../results/apple_mps_2030/) |
| S7 | Reviewed 56 candidate pairs, grouped 46 conservatively and retained ten as distinct | [Decision table](../dataset_metadata/near_duplicate_audit/pair_decisions.csv) |
| S8 | Excluded 23 training and five validation images while retaining all 54 test photos | [Strict preparation](../results/apple_mps_strict/logs/S8_strict_dataset.log) |
| S9 | Trained nine models for eight epochs each on the strict split | [Training logs](../results/apple_mps_strict/logs/) |
| Freeze | Fixed the primary comparison and nine checkpoint identities | [Protocol record](strict_test_freeze.json) |
| S11 | Evaluated 54 images in ten conditions per checkpoint | [Evaluation log](../results/final_test/logs/S11_Final_Test_Evaluation.log) |
| Analysis | Recomputed all 90 test scores from 4,860 predictions and combined the 169 recorded epochs across both platforms | [Findings and downloadable tables](FINDINGS.md) |

The earlier entry below records the validation stage. The final comparison uses the strict MPS checkpoints only.

## 24 November 2026 | CUDA validation

**Recorded date:** 2026-11-24

| Milestone | Evidence | Status |
| --- | --- | --- |
| Research questions / preliminary literature review | CSE791 working proposal | Drafted |
| Dataset access | Hugging Face streaming from PC | Verified |
| SKU count audit | 141,931 train + 55,376 test rows; 9,691 class IDs | Verified |
| Visual preview | 30 SKU contact-sheet review | Verified |
| Initial extraction | 11 classes, 734 images | Verified |
| Exact-duplicate diagnosis | 10 duplicate groups; ambiguous 8227/8631 | Verified |
| Conservative cleaned dataset | 9 classes; 427/105/54 train/val/test | Verified |
| EfficientNet-B0 training | 3 policies × 3 seeds | Completed |
| Corruption severity evaluation | 105 validation images; blur/low light/occlusion | Completed |
| Official test evaluation | No test metrics in 9 run configs | Not done |
| Independent near-duplicate and visual label audit | Risk recorded | Not done |
| Final journal-style manuscript and research gap verification | Pending scholarly review | Not done |

### Observations

Across three training seeds, targeted augmentation has the largest mean advantage over generic augmentation under severe blur (+12.063 percentage points), but does not show superiority on severe occlusion (−0.317 pp) and incurs a slight decrease in clean validation accuracy (−0.952 pp). Small sample size and a fixed partition limit broad claims.

**Project:** CSE791 Retail SKU Robustness · **Scope:** retail SKU classification pilot (not packaged-grocery-only).
