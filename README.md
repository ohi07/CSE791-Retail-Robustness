# CSE791 — Retail SKU Classification Robustness
Abdur Rahman Ohi · Department of Computer Science and Engineering, BRAC University


**Research topic:** Evaluating Targeted Data Augmentation for Robust Retail Product Classification Under Image Degradation.

This repository documents an MSc CSE791 empirical pilot comparing three training-time augmentation policies for fine-grained retail SKU recognition. The fixed classifier is **ImageNet-pretrained EfficientNet-B0**. Historical CUDA and Mac experiments are validation-only; the additional frozen conservative MPS protocol has completed its held-out test evaluation.

[Detailed results and charts](docs/FINDINGS.md) · [Windows CUDA and Mac MPS setup](docs/ENVIRONMENTS.md) · [Work log and run records](docs/PROGRESS_LOG.md)

## Final held-out findings (conservative MPS protocol)

| Condition | Basic | Generic | Targeted |
| --- | ---: | ---: | ---: |
| Clean | **94.44 ± 1.85** | 88.27 ± 4.66 | 90.12 ± 1.07 |
| Severe blur | 71.60 ± 10.20 | 77.16 ± 1.07 | **85.19 ± 3.21** |
| Severe low light | 91.98 ± 3.85 | 88.89 ± 3.21 | **92.59 ± 0.00** |
| Severe occlusion | 83.95 ± 15.08 | 87.04 ± 8.49 | **87.65 ± 5.95** |

Accuracy (%) mean ± sample SD across 3 fixed MPS seeds; 54 shared test images, 10 conditions per seed. Primary endpoint: +8.02 percentage points targeted versus generic severe blur (positive in all three seeds). These are descriptive outcomes, not statistical significance. Full verified predictions and metrics: [results/final_test](results/final_test/README.md).

![Test accuracy across all severity levels](figures/test_accuracy.svg)

Basic led on clean photos. Under severe blur, Targeted made 138 correct decisions compared with 125 for Generic. SKU 2885 accounted for seven of the thirteen extra correct decisions. Under severe occlusion the gap was just one decision. See the [product breakdown and macro F1 curves](docs/FINDINGS.md).

## Research questions

1. How does classification accuracy vary with blur, low illumination, and partial occlusion at increasing severities?
2. Does degradation-specific augmentation improve robustness over minimal and conventional augmentation?
3. Is there a trade-off in clean-image performance?

## Verified dataset and evaluation

- Source: [Nyris-hosted Products-10K variant](https://huggingface.co/datasets/nyris/products10k-v1). This is a community-hosted variant, not a guarantee of exact parity with the original competition release.
- Initial extraction: **11 selected SKU labels, 734 images** (535 train, 133 validation, 66 original test).
- Exact decoded-pixel audit detected **10 duplicate groups**, including cross-class ambiguities; classes **8227** and **8631** were excluded conservatively.
- Cleaned pilot: **9 SKUs, 586 images** — **427 train / 105 validation / 54 test**.
- Strict evaluation used **404 training, 100 validation and 54 test images** after 28 further development exclusions.
- Verified zero remaining exact-pixel duplicate groups and no original-test split contamination. Near-duplicates and identity consistency have **not** been comprehensively audited.
- Nine SKU IDs: `2885, 2929, 2937, 7378, 7488, 7592, 7964, 8424, 8627`.
- Selected samples span **cosmetics, necklaces, and handbags**. They are **not a packaged-grocery-only benchmark**.
- Official test data (6 images per class) remained unused in historical validation runs; it was evaluated once using the nine frozen strict MPS checkpoints.

## Historical CUDA validation protocol

- Backbone: ImageNet-pretrained EfficientNet-B0.
- Policies: `basic`, `generic`, `targeted`.
- Runs: three seeds (`2026`, `2027`, `2028`) for each policy; **8 epochs** per run; batch size **16**; learning rate **0.0002**.
- GPU: NVIDIA RTX 4090, PyTorch CUDA runtime 12.8.
- Model selection uses **validation macro-F1**. Corruption testing is on the same 105 held-out validation images.
- Corruption types: Gaussian blur, low brightness, rectangular occlusion; three severity levels each.
- Reported means and **sample standard deviations** use the three independently trained seeds; these are *not* 95% confidence intervals.

## Earlier CUDA validation findings

Accuracy (%) averaged across three seeds:

| Condition | Basic | Generic | Targeted |
| --- | ---: | ---: | ---: |
| Clean | 96.19 ± 0.95 | **96.83 ± 0.55** | 95.87 ± 0.55 |
| Severe blur | 65.08 ± 4.50 | 71.75 ± 4.89 | **83.81 ± 3.30** |
| Severe low light | 89.52 ± 0.95 | 93.02 ± 1.10 | **95.56 ± 1.98** |
| Severe occlusion | 79.37 ± 2.75 | **83.81 ± 2.52** | 83.49 ± 4.29 |

Targeted augmentation improves severe-blur validation accuracy by **12.06 percentage points** over Generic on average; it does *not* outperform Generic on severe occlusion, and its clean validation accuracy is **0.95 percentage points lower**. This is an exploratory small-sample study; do not generalize beyond these data without additional controls.

Raw summary: [results/summary_all_severities.csv](results/summary_all_severities.csv).

## Project status (updated 29 December 2026)

- [x] Literature review and question definition (draft)
- [x] Dataset access, metadata audit and visual SKU screening
- [x] Split-preserving exact-duplicate repair and audit
- [x] CUDA-ready EfficientNet-B0 pipeline
- [x] 3 policies × 3 training seeds; validation corruption analysis
- [x] Supplementary Apple MPS validation runs (three policies, seed 2030)
- [x] Cross-split dHash screening and visual candidate review
- [x] Execute conservative sensitivity protocol (9 MPS validation runs)
- [ ] Complete broader label/capture review
- [ ] Confirm degradation severities against real mobile-camera conditions
- [x] Freeze experiment protocol and perform single final test evaluation
- [ ] Expand to a coherent, larger SKU sample and/or real-world smartphone images
- [ ] Final ACM manuscript and release review

## Additional analysis (29 December 2026)

The [Apple MPS validation records](results/apple_mps_2030/README.md) replicate the severe-blur advantage at seed 2030, separately from the CUDA three-seed summary. The [conservative near-duplicate sensitivity protocol](docs/STRICT_PILOT.md) documents 56 cross-split image-pair candidates and an additional 28 development exclusions; the strict variant preserves all 54 official test images. Strict training is complete: [nine conservative MPS validation runs](results/apple_mps_strict/README.md). The [frozen test protocol](docs/FINAL_TEST_PROTOCOL.md) was executed on all nine checkpoints with no retraining. See [final held-out results](results/final_test/README.md). No claim of complete near-duplicate or capture-session independence is made.

## Apple Silicon (M1/M2/M3/M4)

For native macOS MPS training and setup, see [Mac setup guide](docs/MAC_SETUP.md). The original CUDA training code and historical validation results are preserved; the Mac training entrypoint is `src/train_pilot_mac.py`.

## Reproducing locally

Training and data-preparation scripts are in `src/`; the recorded experiments are under `results/<policy>/seed_<seed>/`. Reproduction details are available in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

Dataset images, `.venv`, model checkpoints, and temporary caches are excluded via [.gitignore](.gitignore).

Products-10K images are not redistributed in this repository; access the source dataset under its applicable terms.

## Scope and limitations

This is a **fixed small-subset retail SKU pilot**, not an FMCG or full Products-10K benchmark. Held-out test performance is measured on the 54 reserved images, but statistical superiority and broad real-world generalization are not established. The three random-seed training outcomes share one fixed validation split; there is substantial uncertainty due to sample size and class selection.

