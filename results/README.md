# Results

- `baseline_curve_train_dev.csv`, `baseline_curve_train_dev_sparse.csv`:
  baseline-only HOTA vs detector-call fraction (fixed strides 1, 2, 4, 8,
  16, 32) on 5 DanceTrack train dev sequences (data_manifest/README.md).
  Produced by `sdb.baseline_curve` from detections cached by `sdb.detect`
  on 2026-11-05 (commit 10aa45b code). No trigger rule was run. Grounding
  for direction 1's call budget and margins, never gate evidence.
  Strides 16 and 32 were added after 2, 4, 8 showed no bend within the
  5-point margin; same code, same cached detections.

- `d22_stride_dev.csv` (720 rows), `d22_oracle_dev.csv` (60 rows), `d22_oracle_summary.csv` (60 rows),
  `d22_oracle_schedules.json`, `*.meta.json`: Goal 16 / D22 (exploratory, dev only, GT read by the oracle;
  never gate evidence). LK fixed stride 8/12/16 (all phases) and the segment-DP oracle schedules at
  1 in 8/12/16 on the 20 DanceTrack train1 sequences, `scripts/d22_oracle.sh` @ 4bf8e03 (code bfe6fdc),
  2026-12-07, passes A and B byte-identical. Per-sequence box-error tables stay in `runs/d22/oracle_A/`
  (git-ignored, 11 MB); their sha256 lines are in `d22_oracle_tables.sha256`.
