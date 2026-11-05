# Results

- `baseline_curve_train_dev.csv`, `baseline_curve_train_dev_sparse.csv`:
  baseline-only HOTA vs detector-call fraction (fixed strides 1, 2, 4, 8,
  16, 32) on 5 DanceTrack train dev sequences (data_manifest/README.md).
  Produced by `sdb.baseline_curve` from detections cached by `sdb.detect`
  on 2026-11-05 (commit 10aa45b code). No trigger rule was run. Grounding
  for direction 1's call budget and margins, never gate evidence.
  Strides 16 and 32 were added after 2, 4, 8 showed no bend within the
  5-point margin; same code, same cached detections.
