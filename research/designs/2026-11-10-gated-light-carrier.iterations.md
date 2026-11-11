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

## Attempt 01 (configs/d10_attempt01.json: D9 config + amb_iou 0.3)
- Runs: pass A of 2026-11-11 morning lost (SIGSEGV in evaluation, host); re-run at 0a57811
  gave pass A (kept, OC-094) and a crashed pass B; pass B re-run with
  `D10_RESUME=B` (code @ 9e3df8f; sdb/ unchanged since 255fad5): exit 0, 540 + 540 rows,
  A == B (CSV and tracker files), sha256 a90fc9f9….
- proxy-d10 against LK stride 8 (n = 45): boot lower −0.7279, t lower −0.7372, min
  leave-one-out lower −0.7851 (without v_gQNyhv8y0QY_c003), mean IDSW difference −4.116
  → **pin_ok True** (all four conditions of the owner's pin rule met).
- Diagnostics (exploratory, dev GT; research/diagnostics/d10_attempt_diag.py 01, output
  research/diagnostics/d10_attempt01_diag_output.txt):

  | arm | HOTA | DetA | AssA | MOTA | IDF1 | IDSW |
  |---|---|---|---|---|---|---|
  | LK stride 8 | 25.87 | 21.80 | 32.83 | −243.14 | 24.20 | 78.67 |
  | LK stride 12 | 24.45 | 20.83 | 30.74 | −248.93 | 23.29 | 81.27 |
  | D9 unchanged s12 | 24.80 | 21.11 | 31.09 | −249.81 | 23.10 | 86.93 |
  | attempt 01 s12 | 25.51 | 21.34 | 32.62 | −248.36 | 23.85 | 74.56 |

  Paired differences of attempt 01: vs LK stride 8 HOTA −0.36 (better on 13/45), DetA
  −0.46, AssA −0.20, MOTA −5.22, IDSW −4.12; vs LK stride 12 HOTA +1.06 (37/45), IDSW
  −6.71; vs D9 unchanged HOTA +0.70 (33/45), AssA +1.53, IDSW −12.37. Veto share 0.189
  of Hungarian pairs (1,014,911 / 5,375,364).
- Reading: the veto removes D9's identity cost on dev (IDSW below LK stride 8 and well
  below D9), the HOTA point estimate stays below LK stride 8 (−0.36) and MOTA is worse
  (−5.22). Pin decision: owner (val use).
