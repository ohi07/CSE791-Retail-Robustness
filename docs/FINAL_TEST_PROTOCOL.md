# Frozen strict held-out evaluation protocol

Frozen before running test evaluation, 29 December 2026. Primary analysis uses the conservative 558-image partition (404 train, 100 validation, 54 original test). All 54 official test identities match the archived original manifest; the strict development subset omits 23 train and 5 validation images. Test labels were used for dataset-quality review only, not model selection or prediction-based tuning. Perceptual candidate screening remains incomplete; no claim of total capture independence is made.

Evaluate all nine already selected best-validation-macro-F1 checkpoints (three policies x seeds 2030, 2031, 2032). The uploaded checkpoint and config SHA-256 hashes are fixed in strict_test_freeze.json. No retraining, new model selection, threshold tuning or test-based exclusion. Use the unchanged training module's preprocessing, Gaussian blur, low-light and occlusion schedules, and seed-specific deterministic corruption generation; within a seed the same corruption is used for every policy. Report accuracy and macro-F1 for clean plus all nine degradation conditions, per seed and mean/sample SD. Primary endpoint: targeted minus generic severe-blur accuracy in percentage points; clean and remaining conditions are secondary/descriptive. Report results even if unfavorable. The three runs are not three independent test datasets; sample SD describes seed variability, not a confidence interval. Small sample size and potential residual leakage limit generalization. Do not mix these test results with historical validation summaries.

After reviewing this document:
```bash
python src/evaluate_strict_checkpoints.py --confirm-frozen-test
```

The evaluator validates the actual image hashes and existing run/checkpoint identity before inference, and refuses an existing output directory. Exact runtime behavior requires the original Mac and its local images/checkpoints; not executed in the repository environment. Preserve any partial outputs if interrupted and document any retry. All nine models use frozen validation-selected weights.
