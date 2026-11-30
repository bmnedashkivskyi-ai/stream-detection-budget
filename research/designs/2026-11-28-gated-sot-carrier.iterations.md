# Iteration log — D17 (Goal 11, direction 2): NanoTrack per track with an ambiguity fallback to LK at stride 12

Design Note: research/designs/2026-11-28-gated-sot-carrier.md
Plan: docs/superpowers/plans/2026-11-28-d17-gated-sot-carrier.md
Dev: all 45 SportsMOT train sequences, stride 12, 12 phases, A/B. Base: results/d15_dev_d10.csv.
Budget: up to 3 attempts (owner, Ruling 2026-11-28 "D17 attempt budget: up to 3 dev attempts").
Pin rule: `.venv/bin/python -m sdb.gate_stats proxy-d16 results/d15_dev_d10.csv
results/d17_dev_attemptNN.csv` prints pin_ok True (as D16, OC-138). The first attempt that passes is
pinned; none after it is run.

All numbers below are exploratory dev numbers.

## Attempt 01 (configs/d17_attempt01.json, sha256 c48db0cd…: model nano, min_score 0.0, amb_iou 0.3)
- Run: `scripts/d17_attempt.sh 01` (code @ f770b2d), 2026-11-28 20:46 to 2026-11-30 03:20 UTC,
  30 h 34 min wall for A and B, no host failure. Final: exit 0, 540 rows, A == B (CSV and tracker
  files), sha256 db254cb5…; meta tracker "sotg", dets_sha256 equal to the base's.
- proxy-d16 against the dev base (n = 45): hota_ci_lower 0.7691442837147041, mota_mean
  4.256530922260301, idsw_mean −10.149999999999997 → **pin_ok True**.
- Diagnostics (research/diagnostics/d17_attempt_diag.py 01, output
  research/diagnostics/d17_attempt01_diag_output.txt), per-sequence 12-phase means:

  | arm | HOTA | DetA | AssA | MOTA | IDF1 | IDSW |
  |---|---|---|---|---|---|---|
  | D10 (dev base) | 25.51 | 21.34 | 32.62 | −248.36 | 23.85 | 74.56 |
  | sotg attempt 01 | 26.55 | 21.60 | 34.71 | −244.11 | 25.49 | 64.41 |

  Differences (mean, median, sequences better): HOTA +1.037, +0.785, 40/45; DetA +0.251, +0.209,
  35/45; AssA +2.091, +1.873, 40/45; MOTA +4.257, +3.744, 45/45; IDF1 +1.645, +1.597, 44/45;
  IDSW −10.150, −7.583, 44/45.
- Against D16 attempt 03 (the same tracker without the fallback): HOTA −0.661, DetA −0.132, AssA
  −1.085, MOTA −1.121, IDF1 −1.051, IDSW −14.178.
- Counters: 20,941,581 tracker updates, 0 not taken, 5,742,424 inits, 0 failed inits; ambiguous
  4,479,716 (0.2139 of updates). Mean per-frame carrier time 492.53 ms against 68.05 ms for the base.
- Reading (exploratory): the fallback removed the identity-switch excess of D16 attempt 03 and gives
  fewer switches than D10 on 44 of 45 sequences, at the cost of part of attempt 03's HOTA and MOTA
  gain (the Design Note's named risk, partly). Pinned by the rule; attempts 02 and 03 are not run.
