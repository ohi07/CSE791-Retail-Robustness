# Reproducibility, provenance and release checklist

## Provenance

Dataset: `nyris/products10k-v1` (Hugging Face community-hosted mirror, accessed 2026-11-24). Original test retained. The data's own license and upstream usage conditions should be consulted; **do not commit product images**.

### Source audit

- 11 provisional classes, 734 records: train=535, val=133, test=66.
- Exact image duplicate audit detected 10 duplicate groups including conflicting classes `8227` and `8631`.
- Conservative repair excluded both ambiguous classes and two remaining duplicates, retaining 586 records.
- Cleaned partition: 427 train / 105 val / 54 original test from **9 classes**.
- Exact saved-JPEG decoded-pixel hash duplicate groups: 0.
- `BLOCKS_TRAINING: false`, `official_test_isolation_violated: false`.
- Risks not resolved: perceptually near-duplicate images, capture-session dependence, SKU-label identity errors, selected category representativeness, low test size.

### Model setup and experiment trace

Use the [Windows and macOS instructions](ENVIRONMENTS.md) from the repository root. The remaining notes describe the historical CUDA runs.

- Architecture: EfficientNet-B0 (pretrained ImageNet weights); cross-entropy classification.
- Model selection: validation macro-F1. Final reported validation uses selected checkpoint and the same 105 val images.
- Conditions: clean, Gaussian blur, darkening, rectangular occlusion. The exact parameters are implemented by `train_pilot.py`.
- Same validation samples are reused across degradation conditions; do not interpret the reported n=105 per condition as independent samples.
- Numerical summaries are mean/sample standard deviation across **three training runs**, not confidence intervals.
- The official 54 test images were sealed in all nine run configuration records.

## Suggested repository content

```text
src/check_gpu.py
src/train_pilot.py
src/verify_pilot.py
src/plot_validation.py
src/extract_selected_skus.py
src/fix_pilot_duplicates.py
dataset_metadata/selected_skus_pilot.csv
dataset_metadata/manifest.csv                # ONLY sanitized, portable relative paths
dataset_metadata/audit.json
dataset_metadata/CLEANING_DECISIONS.csv
results/<basic|generic|targeted>/seed_<2026|2027|2028>/
    config.json
    history.json
    RUN_LOG.md
    val_metrics.json
    val_predictions.csv
results/summary_all_severities.csv
figures/severe_degradation_comparison.png
figures/blur_severity_curve.png
paper/main.tex
paper/references.bib
```

### Pre-publish checks

1. Check `manifest.csv`, log files and configs for personal directory paths and private tokens. Sanitize directory paths before pushing.
2. Do not publish original images, weights, caches, absolute filesystem layout, or downloaded papers without redistribution rights.
3. Ensure model source matches original validation metrics rather than regenerated or revised code.
4. Keep `best.pt` locally; optionally release via a separately licensed, documented model release later.
5. Label historical validation and frozen test results separately. The [work log](PROGRESS_LOG.md) records the completed test and the [findings](FINDINGS.md) describe remaining limitations.
