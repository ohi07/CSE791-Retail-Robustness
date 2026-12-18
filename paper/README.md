# CSE791 — ACM Research Proposal

This directory contains the ACM-format research proposal, figures, literature appendix, and editable LaTeX files.

**Study:** Evaluating Targeted Data Augmentation for Robust Retail Product Classification Under Image Degradation.

## Files

| File | Purpose |
| --- | --- |
| `main.tex` | Main ACM `acmart` / `sigconf` LaTeX source |
| `references.bib` | Bibliography database |
| `main.bbl` | Generated bibliography for reproducible compilation |
| `main.pdf` | Compiled midterm proposal |
| `blur_severity_curve.png` | Three-seed validation blur robustness figure used in the proposal |
| `severe_degradation_comparison.png` | Supplementary validation figure |
| `Literature_Matrix_and_Search_Log_Appendix.pdf` | Literature matrix and search-log appendix |
| `results_table.tex` | Standalone table for reuse; avoid including it twice if the table already appears inside `main.tex` |

## Build in Overleaf

1. Upload the contents of this directory to a new Overleaf project.
2. Set `main.tex` as the main/root document and select **pdfLaTeX**.
3. Compile the document with the `references.bib` bibliography. `main.bbl` is supplied as a fallback for limited environments.
4. Check the compiled figures, citations, bibliography, and appendix layout.

## What the paper reports

- **Dataset:** Nyris-hosted Products-10K subset, conservatively cleaned to **9 retail SKU classes and 586 images** (427 train, 105 validation, 54 original test).
- **Model:** ImageNet-pretrained **EfficientNet-B0**.
- **Training protocols:** Basic, Generic, and Targeted augmentation; **3 seeds each (2026, 2027, 2028)**.
- **Evaluation:** Clean validation images and controlled blur, low-light, and occlusion at three severity levels.
- **Preliminary finding:** Targeted augmentation improves *severe-blur* validation accuracy by approximately **12.06 percentage points** over Generic on average; improvements are not universal across degradation types.
- **Important distinction:** The reported scores are from **validation images only**. The reserved original test split has **not** been evaluated, and no statistical-significance claim is made.

The selected products include cosmetics, necklaces, and handbags. This pilot is **not** a packaged-grocery-only study. Exact decoded-pixel duplicates were removed; perceptual near-duplicates and label consistency still require independent review.

Training scripts, dataset metadata, and per-run metrics are in `src/`, `dataset_metadata/`, and `results/`.

## Research artifacts

See the [repository README](../README.md) for the study overview and [reproducibility notes](../docs/REPRODUCIBILITY.md) for recorded commands and limitations.
