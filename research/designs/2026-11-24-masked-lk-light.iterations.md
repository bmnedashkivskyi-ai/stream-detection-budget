# Iteration log — D15 (Goal 10, direction 1): D10 light carrier with the background-masked LK step at stride 12 on SportsMOT

Design Note: research/designs/2026-11-24-masked-lk-light.md
Plan: docs/superpowers/plans/2026-11-24-d15-masked-lk-light.md
Dev: all 45 SportsMOT train sequences, stride 12, 12 phases, A/B. Base: results/d15_dev_d10.csv
(D10 attempt 01 re-run; started at c5146eb, meta git_commit 010ef6e, the same sdb/; equal row for row to results/d10_dev_attempt01.csv on the
metric columns). Budget: up to 3 attempts (owner, Goal 10 Ruling). Pin rule:
`.venv/bin/python -m sdb.gate_stats proxy-d15 results/d15_dev_d10.csv results/d15_dev_attemptNN.csv`
prints pin_ok True (HOTA paired bootstrap 95% CI lower bound > 0, seed 20261124; mean MOTA
difference > 0; mean IDSW difference ≤ 0). The first attempt that passes is pinned; none after it
is run.

All numbers below are exploratory dev numbers.

## Attempt 01 (configs/d15_attempt01.json, sha256 b26d75ad…: D10 keys, bg_tol 1.0, fg_min 0.25)
- Run: `scripts/d15_attempt.sh 01` (code @ 2767968), 2026-11-24 15:10 to 18:54 UTC, 3 h 45 min
  wall for A and B, no host failure (XMP off). Final: exit 0, 540 rows, A == B (CSV and tracker
  files), sha256 30ccac56…; meta tracker "lightb", dets_sha256 and light_dets_sha256 equal to the
  base's.
- proxy-d15 against the dev base (n = 45): hota_ci_lower 0.056350880001130046, mota_mean
  0.7492674186608392, idsw_mean −5.850000000000001 → **pin_ok True**.
- Diagnostics (research/diagnostics/d15_attempt_diag.py 01, output
  research/diagnostics/d15_attempt01_diag_output.txt), per-sequence 12-phase means:

  | arm | HOTA | DetA | AssA | MOTA | IDF1 | IDSW |
  |---|---|---|---|---|---|---|
  | D10 (dev base) | 25.51 | 21.34 | 32.62 | −248.36 | 23.85 | 74.56 |
  | lightb attempt 01 | 25.76 | 21.36 | 33.22 | −247.61 | 24.10 | 68.71 |

  Differences (mean, median, sequences better): HOTA +0.255, +0.318, 28/45; DetA +0.017, +0.009,
  25/45; AssA +0.599, +0.626, 29/45; MOTA +0.749, +0.128, 23/45; IDF1 +0.256, +0.416, 29/45;
  IDSW −5.850, −0.667, 26/45.
- Counters: snap_pairs 5,374,636 against 5,375,364 in the base (ratio 0.9999); snap_vetoed
  1,030,622 against 1,014,911. Masked steps 0.274 of LK track steps (per-sequence quartiles
  0.197 / 0.270 / 0.318); dropped 0.194.
- Reading (exploratory): the margin is smaller than D13's masked step against plain LK on the
  same sequences (HOTA +0.66, IDSW −13.75 in the D13 log); the MOTA gain has a median of +0.128
  and 23/45 sequences better, so the mean is carried by part of the sequences. Pinned by the rule;
  attempts 02 and 03 are not run.
