# Conservative MPS validation experiments (29 December 2026)

Nine completed runs, 3 policies x 3 seeds (2030–2032), eight epochs, batch size 8, pretrained EfficientNet-B0. All nine configs specify MPS and no final test. Dataset: 404 train, 100 validation, 54 original test; 558 records and 558 unique recorded hashes. The manifest is a subset of the original with exactly the original test identities retained. Archive CRC passed; checkpoint files are present and their SHA-256 hashes are recorded in docs/strict_test_freeze.json. All 90 recorded validation-condition accuracy and macro-F1 metrics were independently recalculated from 9,000 predictions. Physical images were not part of the archive. Checkpoint contents have not been run here.

See summary.csv for full mean/sample standard deviation across seeds. Validation-only; no test outcomes. The original dataset and CUDA results remain separate. Local machine paths removed; product images and checkpoints retained privately.
