# Conservative near-duplicate sensitivity protocol

Recorded 29 December 2026. The 586-image exact-deduplicated dataset, CUDA validation runs and Apple MPS validation runs remain unchanged. All 586 Mac manifest records match the archived identity fields (SKU, split, original split, source image ID, decoded-pixel hash). The local 586-file hash audit reported zero mismatches. Metrics were independently recalculated from the 3,150 saved validation predictions (30/30 condition checks passed).

A 64-bit grayscale difference hash (9 x 8 image, adjacent horizontal differences) screened cross-split pairs at Hamming distance <=5. The private 12-page visual comparison contained 56 candidate pairs: 29 train/test, 12 val/test, 15 train/val. Nine different-SKU matches were visually distinct; pair 53 depicts lipstick versus its outer package. The remaining 46 same-SKU pairs are conservatively grouped for a sensitivity analysis; this is not a claim that all 46 are duplicates. Some contain apparent reused photographs with different promotional overlays. Group connected components; keep original test images, exclude linked train/val images, and otherwise exclude train images linked to validation. This retains 404 train, 100 val, 54 test (558 total, all 9 classes). No test predictions were used to choose exclusions. Screening is not exhaustive, and visual label/capture-session provenance remains limited.

```bash
python src/prepare_strict_pilot.py
python src/prepare_strict_pilot.py --apply
```

Run three policies with seeds 2030, 2031, 2032, eight epochs, batch 8, workers 0, pretrained EfficientNet-B0, same learning rate and corruption settings. Keep the strict runs in results_mac_strict and report separately from original CUDA and MPS validation experiments. For a controlled dataset comparison, use matched MPS seeds and settings on both partitions; only 2030 has been run on the original partition as of this document. Do not tune based on test predictions. Evaluate saved checkpoints directly after freezing the protocol; no test evaluation has been performed. Do not redistribute product images, checkpoints or the private comparison PDF.

The filter and its decisions are available in the repository. The strict training and physical-copy verification must still be performed on the user's machine.
