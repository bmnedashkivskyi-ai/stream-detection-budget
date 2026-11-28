# Iteration log — D16 (Goal 11, direction 1): single-object tracker per track as the carrier at stride 12

Design Note: research/designs/2026-11-25-sot-carrier.md
Plan: docs/superpowers/plans/2026-11-25-d16-sot-carrier.md
Dev: all 45 SportsMOT train sequences, stride 12, 12 phases, A/B. Base: results/d15_dev_d10.csv
(OC-123). Budget: up to 3 attempts (owner, Goal 11 Ruling). Pin rule:
`.venv/bin/python -m sdb.gate_stats proxy-d16 results/d15_dev_d10.csv results/d16_dev_attemptNN.csv`
prints pin_ok True (HOTA paired bootstrap 95% CI lower bound > 0, seed 20261125; mean MOTA
difference > 0; mean IDSW difference ≤ 0). The first attempt that passes is pinned; none after it
is run.

All numbers below are exploratory dev numbers.

## Attempt 01 (configs/d16_attempt01.json, sha256 9973059a…: model vit, min_score 0.0)
- Run: `scripts/d16_attempt.sh 01` (code @ ab892b8), 2026-11-25 12:06 to 2026-11-26 07:39 UTC,
  19 h 33 min wall for A and B, no host failure. Final: exit 0, 540 rows, A == B (CSV and tracker
  files), sha256 99b9a992…; meta tracker "sot", dets_sha256 equal to the base's.
- proxy-d16 against the dev base (n = 45): hota_ci_lower 0.6980830413666497, mota_mean
  6.306305967160913, idsw_mean 15.09814814814815 → **pin_ok False** (HOTA and MOTA hold; IDSW fails).
- Diagnostics (research/diagnostics/d16_attempt_diag.py 01, output
  research/diagnostics/d16_attempt01_diag_output.txt), per-sequence 12-phase means:

  | arm | HOTA | DetA | AssA | MOTA | IDF1 | IDSW |
  |---|---|---|---|---|---|---|
  | D10 (dev base) | 25.51 | 21.34 | 32.62 | −248.36 | 23.85 | 74.56 |
  | sot attempt 01 | 26.85 | 22.18 | 34.25 | −242.06 | 25.46 | 89.66 |

  Differences (mean, median, sequences better): HOTA +1.338, +1.155, 36/45; DetA +0.831, +0.563,
  45/45; AssA +1.625, +1.961, 33/45; MOTA +6.306, +5.465, 45/45; IDF1 +1.607, +1.094, 32/45;
  IDSW +15.098, +15.167, 7/45.
- Counters: 21,047,805 tracker updates, 3,596 not taken (0.0002), 1,266,304 inits, 0 failed inits.
  Mean per-frame carrier time 333.74 ms against 68.05 ms for the base.
- Largest IDSW increases: v_HdiyOtliFiw_c010 +62.25 (base 142.42), v_2j7kLB-vEEk_c009 +58.17
  (base 319.58), v_gQNyhv8y0QY_c013 +41.42 (base 57.50).
- Reading (exploratory): the tracker places boxes better (DetA and MOTA up on every sequence) but
  switches identities more often: the Design Note's named risk. With min_score 0.0 almost every
  update is taken (0.02% rejected), so the tracker's own score never stops a jump.

## Attempt 02 (configs/d16_attempt02.json: model vit, min_score 0.5) — written before the run (OC-133)
- Change from 01: min_score 0.0 → 0.5, to stop the identity jumps that failed attempt 01's IDSW condition.
- Reason, from a dev diagnostic (research/diagnostics/d16_score_diag.py, output
  research/diagnostics/d16_score_diag_output.txt; 4 train sequences, stride 12 phase 0, attempt 01
  config, no metric): of 264,726 tracker updates, 1,022 moved the box from one ground-truth person to
  another (IoU ≥ 0.5 before and after) and 48,905 stayed on the same person. Scores below 0.5 hold
  54% of the jumps and 13% of the same-person updates; below 0.4, 29% and 4%.
- Run: `scripts/d16_attempt.sh 02` (code @ bd63c91), 2026-11-26 07:57 to 2026-11-27 09:08 UTC,
  25 h 11 min wall for A and B (A 12 h 22 min), no host failure. Final: exit 0, 540 rows, A == B
  (CSV and tracker files), sha256 ac1eaeaf…; dets_sha256 equal to the base's.
- proxy-d16 against the dev base (n = 45): hota_ci_lower −1.496527825651311, mota_mean
  1.1909773627266864, idsw_mean 15.475925925925928 → **pin_ok False** (HOTA and IDSW fail).
- Diagnostics (research/diagnostics/d16_attempt_diag.py 02, output
  research/diagnostics/d16_attempt02_diag_output.txt), per-sequence 12-phase means:

  | arm | HOTA | DetA | AssA | MOTA | IDF1 | IDSW |
  |---|---|---|---|---|---|---|
  | D10 (dev base) | 25.51 | 21.34 | 32.62 | −248.36 | 23.85 | 74.56 |
  | sot attempt 02 | 24.95 | 21.14 | 31.65 | −247.17 | 22.79 | 90.04 |

  Differences (mean, median, sequences better): HOTA −0.557, +0.509, 26/45; DetA −0.206, +0.284,
  32/45; AssA −0.976, +0.780, 25/45; MOTA +1.191, +2.396, 31/45; IDF1 −1.055, +0.264, 23/45;
  IDSW +15.476, +4.333, 14/45.
- Counters: 22,083,615 updates, 3,858,218 not taken (0.1747), 5,120,926 inits, 0 failed inits.
  Mean per-frame carrier time 432.76 ms.
- Against attempt 01: IDSW lower on 28/45 sequences (median difference to the base +4.33 against
  +15.17), but a few sequences rose sharply (v_1yHWGw8DH4A_c609 49.2 → 175.5, v_iIxMOsCGH58_c013
  47.5 → 136.6, base → 02). Across sequences the share of updates not taken correlates with the
  IDSW change from 01 to 02 (r = 0.682); the sequences with 25–40% of updates frozen are the ones
  that rose.
- Reading (exploratory): freezing the box and re-initialising on it stops some jumps but, where it
  happens often, loses the person; the threshold trades one identity error for another.

## Attempt 03 (configs/d16_attempt03.json: model nano, min_score 0.0) — written before the run (OC-134)
- Change: from attempt 01, model vit → nano (min_score 0.0 as in 01); owner's choice
  ("NanoTrack, без порогу (Recommended)") after attempt 02.
- Reason: attempt 02's threshold traded jumps for lost people (see above); attempt 03 asks whether a
  different tracker makes fewer identity jumps at no threshold. Last of the 3 attempts.
- Run: `scripts/d16_attempt.sh 03` (code @ 6896d28), 2026-11-27 10:09 to 2026-11-28 07:15 UTC,
  21 h 06 min wall for A and B, no host failure. Final: exit 0, 540 rows, A == B (CSV and tracker
  files), sha256 e9ab8bb3…; dets_sha256 equal to the base's.
- proxy-d16 against the dev base (n = 45): hota_ci_lower 1.2045858381854981, mota_mean
  5.377321433989929, idsw_mean 4.0277777777777795 → **pin_ok False** (HOTA and MOTA hold; IDSW fails).
- Diagnostics (research/diagnostics/d16_attempt_diag.py 03, output
  research/diagnostics/d16_attempt03_diag_output.txt), per-sequence 12-phase means:

  | arm | HOTA | DetA | AssA | MOTA | IDF1 | IDSW |
  |---|---|---|---|---|---|---|
  | D10 (dev base) | 25.51 | 21.34 | 32.62 | −248.36 | 23.85 | 74.56 |
  | sot attempt 03 | 27.21 | 21.73 | 35.80 | −242.99 | 26.54 | 78.59 |

  Differences (mean, median, sequences better): HOTA +1.698, +1.656, 39/45; DetA +0.383, +0.286,
  38/45; AssA +3.176, +3.360, 38/45; MOTA +5.377, +4.248, 45/45; IDF1 +2.695, +1.793, 40/45;
  IDSW +4.028, +3.167, 16/45.
- Counters: 21,024,961 updates, 0 not taken, 1,262,708 inits, 0 failed inits. Mean per-frame
  carrier time 352.60 ms.
- Largest IDSW increases: v_2j7kLB-vEEk_c009 +35.00 (base 319.58), v_1LwtoLPw2TU_c014 +22.75
  (base 45.42), v_HdiyOtliFiw_c010 +18.08 (base 142.42).

## Budget spent
Three attempts, none met the pin rule; each failed the IDSW condition (+15.10, +15.48, +4.03). No
configuration is pinned and MOT17 train is not used by D16.
