# Iteration log — D13 (Goal 08, direction 2): LK with background-motion masking at stride 12 on SportsMOT

Design Note: research/designs/2026-11-16-background-masked-lk.md
Plan: docs/superpowers/plans/2026-11-16-d13-background-masked-lk.md
Dev: all 45 SportsMOT train sequences, stride 12, 12 phases, A/B. Base: results/d10_dev_base.csv
(LK stride 8 and 12). N = 10 (owner, Ruling 2026-11-16 "Goal 08 direction 2 (D13): background-masked
LK; Goal reading; N = 10 and D11's pin rule"). Pin rule:
`python -m sdb.gate_stats proxy-d11 results/d10_dev_base.csv results/d13_dev_attemptNN.csv`
prints pin_ok True. Shares are over all carried track steps, misses included; "masked" steps use
the foreground median, "dropped" steps are masked steps that dropped at least one background point
(a masked step that drops none equals the plain LK step).

All numbers below are exploratory dev numbers.

## Pre-flight (OC-110; counters only, 3 sequences, phase 0, no metrics)
masked 28,061 / 77,984 track steps (0.360), dropped 19,597 (0.251): above 0.05, bg_tol kept at 1.0.

## Attempt 01 (configs/d13_attempt01.json, sha256 3733d953…: bg_tol 1.0, fg_min 0.25)
- Run: `taskset -c 0-6,8-11 scripts/d13_attempt.sh 01` (code @ ac681d1), 2026-11-16, 4 h 01 min
  wall for A and B, no host failure. Final: exit 0, 540 + 540 rows, metas checked, A == B (CSV
  and tracker files), sha256 05a9953f….
- proxy-d11 against LK stride 8 (n = 45): boot lower −1.0266, t lower −1.0409, min leave-one-out
  lower −1.0633 (without v_2j7kLB-vEEk_c007), mean IDSW difference −11.151, mean MOTA difference
  −3.465 → **pin_ok False** (the three HOTA bounds miss −1 by 0.03–0.06; MOTA misses +1; IDSW
  holds).
- Diagnostics (research/diagnostics/d13_attempt_diag.py 01, output
  research/diagnostics/d13_attempt01_diag_output.txt):

  | arm | HOTA | DetA | AssA | MOTA | IDF1 | IDSW |
  |---|---|---|---|---|---|---|
  | LK stride 8 | 25.87 | 21.80 | 32.83 | −243.14 | 24.20 | 78.67 |
  | LK stride 12 | 24.45 | 20.83 | 30.74 | −248.93 | 23.29 | 81.27 |
  | D13 attempt 01 s12 | 25.11 | 20.91 | 32.21 | −246.61 | 24.02 | 67.52 |

  Against LK stride 12 (the same carrier without the mask): HOTA +0.66 (better on 32/45), AssA
  +1.46, MOTA +2.32 (better on 27/45), IDSW −13.75 (better on 31/45). Against LK stride 8:
  HOTA −0.76, DetA −0.90 (better on 0/45), MOTA −3.46 (better on 2/45), IDSW −11.15 (better on
  37/45).
- Masked steps 0.275 of carried track steps (per-sequence quartiles 0.198 / 0.270 / 0.319);
  dropped 0.199 (0.153 / 0.184 / 0.221).
- Reading: the mask moves the carrier towards LK stride 8 on every metric and past it on
  identity; MOTA recovers about 2.3 of the 5.8 points LK stride 12 loses against stride 8, so
  the pin's MOTA margin (+1) needs about 4.5 more. The GT-centre oracle bounds the gain at about
  8.4 points over LK stride 12 (research/diagnostics/goal08_ceiling_summary_dev.txt).

## Attempt 02 (configs/d13_attempt02.json, sha256 0d1abd69…: attempt 01 with bg_tol 1.0 → 0.5; OC-112)
- Run: `taskset -c 0-6,8-11 scripts/d13_attempt.sh 02` (code @ ca2ee4a), 2026-11-16/17: pass A
  finished; pass B stopped twice on the host ValueError (once in a tracking worker, once in
  evaluation, both with vCPU 7 excluded) and was resumed twice with D13_RESUME=1 (process-log).
  Final: exit 0, 540 + 540 rows, metas checked, A == B (CSV and tracker files), sha256 19122db6….
- proxy-d11 against LK stride 8 (n = 45): boot lower −1.1434, t lower −1.1542, min leave-one-out
  lower −1.1684 (without v_2j7kLB-vEEk_c007), mean IDSW difference −8.295, mean MOTA difference
  −3.823 → **pin_ok False** (HOTA bounds and MOTA fail; IDSW holds).
- Diagnostics (research/diagnostics/d13_attempt_diag.py 02, output
  research/diagnostics/d13_attempt02_diag_output.txt):

  | arm | HOTA | DetA | AssA | MOTA | IDF1 | IDSW |
  |---|---|---|---|---|---|---|
  | LK stride 8 | 25.87 | 21.80 | 32.83 | −243.14 | 24.20 | 78.67 |
  | LK stride 12 | 24.45 | 20.83 | 30.74 | −248.93 | 23.29 | 81.27 |
  | D13 attempt 01 s12 | 25.11 | 20.91 | 32.21 | −246.61 | 24.02 | 67.52 |
  | D13 attempt 02 s12 | 24.94 | 20.89 | 31.84 | −246.97 | 23.90 | 70.38 |

  Against LK stride 12: HOTA +0.49 (better on 37/45), MOTA +1.96 (better on 37/45), IDSW −10.89.
- Masked steps 0.427 (attempt 01: 0.275); dropped 0.262 (0.199).
- Reading: halving bg_tol masks more steps and drops background on more of them, but every metric
  is a little worse than attempt 01 (MOTA −0.36, HOTA −0.17, IDSW +2.9): the extra foreground
  points at 0.5–1 px from the background add noise rather than person motion. The single change
  moved MOTA by about 0.4; the pin's MOTA margin needs about 4.5 over attempt 01.
