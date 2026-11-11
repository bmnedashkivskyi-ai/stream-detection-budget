# Iteration log — D10 (Goal 07, direction 1): ambiguity-gated light carrier at stride 12 on SportsMOT

Design Note: research/designs/2026-11-10-gated-light-carrier.md
Plan: docs/superpowers/plans/2026-11-10-d10-gated-light.md
Dev: all 45 SportsMOT train sequences. Base: results/d10_dev_base.csv (LK stride 8 and 12), reference results/d10_dev_d9ref.csv (D9 unchanged). N = 10. Pin rule (owner Ruling 2026-11-10 "Goal 07 D10: identity bar and robust pin rule"): `python -m sdb.gate_stats proxy-d10` prints pin_ok True.

## Caches train (Task 2)
- scripts/d10_caches.sh train (code @ 306b223), 2026-11-10: exit 0; 4 × 45 files; A == B
  for both detectors; wall 1 h 07 min 45 s. Mean ms per frame (frame 1 excluded): light
  an exploratory 12.05, R50 an exploratory 61.77. Checksums in data_manifest/README.md.

## Dev base (Task 2)
- scripts/d10_base.sh: LK base A and B (code @ 103d9e1) on 2026-11-10, A == B (CSV and
  tracker files); the d9ref A pass was lost (host event, process-log) and the d9ref part
  re-run with `D10_RESUME=d9ref` (code @ 48ed308) on 2026-11-11: exit 0, wall 3 h 26 min,
  540 + 540 rows, metas match, A == B. sha256: base 9aa0e214…, d9ref d547daee….
- Means over 45 sequences of the per-sequence phase means (exploratory, dev):

  | arm | HOTA | DetA | AssA | MOTA | IDF1 | IDSW |
  |---|---|---|---|---|---|---|
  | LK stride 8 | 25.87 | 21.80 | 32.83 | −243.14 | 24.20 | 78.67 |
  | LK stride 12 | 24.45 | 20.83 | 30.74 | −248.93 | 23.29 | 81.27 |
  | D9 unchanged, stride 12 | 24.80 | 21.11 | 31.09 | −249.81 | 23.10 | 86.93 |

- Low HOTA and MOTA far below 0 come from unannotated people, not from an offset:
  research/diagnostics/d10_det_precision.py (5 train sequences, R50 score ≥ 0.5, IoU 0.5)
  gives recall 0.88–0.99 and precision 0.13–0.51, with det frame = GT frame best.
  OC-092 (no filtering, same for both arms) stands.
