# Iteration log — D12 (Goal 08, direction 1): LK with a confidence-gated detector-box velocity at stride 12 on SportsMOT

Design Note: research/designs/2026-11-16-gated-velocity-lk.md
Plan: docs/superpowers/plans/2026-11-16-d12-gated-velocity.md
Dev: all 45 SportsMOT train sequences, stride 12, 12 phases, A/B. Base: results/d10_dev_base.csv
(LK stride 8 and 12). N = 10 (owner, Ruling 2026-11-16 "Goal 08 direction 1 (D12): confidence-gated
detector-box velocity; N = 10 and D11's pin rule"). Pin rule:
`python -m sdb.gate_stats proxy-d11 results/d10_dev_base.csv results/d12_dev_attemptNN.csv`
prints pin_ok True. The blended-step share is over all carried track steps, misses included.

All numbers below are exploratory dev numbers.

## Attempt 01 (configs/d12_attempt01.json, sha256 b002a5c2…: vel_conf 0.75, vel_weight 0.5)
- Run: `taskset`-pinned scripts/d12_attempt.sh 01 (code @ 76ddf04), 2026-11-16, 3 h 32 min
  wall for A and B, no host failure. Final: exit 0, 540 + 540 rows, metas checked, A == B (CSV
  and tracker files), sha256 082effc0….
- proxy-d11 against LK stride 8 (n = 45): boot lower −1.8693, t lower −1.8722, min
  leave-one-out lower −1.8932 (without v_2j7kLB-vEEk_c001), mean IDSW difference +4.553, mean
  MOTA difference −6.158 → **pin_ok False** (all five conditions fail).
- Diagnostics (research/diagnostics/d12_attempt_diag.py 01, output
  research/diagnostics/d12_attempt01_diag_output.txt):

  | arm | HOTA | DetA | AssA | MOTA | IDF1 | IDSW |
  |---|---|---|---|---|---|---|
  | LK stride 8 | 25.87 | 21.80 | 32.83 | −243.14 | 24.20 | 78.67 |
  | LK stride 12 | 24.45 | 20.83 | 30.74 | −248.93 | 23.29 | 81.27 |
  | D12 attempt 01 s12 | 24.22 | 20.79 | 30.21 | −249.30 | 22.92 | 83.23 |

  Paired differences against LK stride 12 (the same carrier without the velocity): HOTA −0.23
  (better on 18/45), AssA −0.53, MOTA −0.38 (better on 10/45), IDSW +1.96 (better on 7/45).
  Against LK stride 8: HOTA −1.65, MOTA −6.16 (better on 0/45), IDSW +4.55.
- Blended steps: 0.1109 of carried track steps (per-sequence quartiles 0.068 / 0.084 / 0.109).
- Reading: blending the detector-box velocity on 11% of steps makes the carrier slightly worse
  than plain LK at stride 12 on every metric, most on identity (IDSW +1.96). The design's other
  risk (false alarms move good boxes off their person) fits this; which blended steps hurt was
  not measured (it needs GT per step). The pin rule needs MOTA about 7 points above LK stride 12;
  a smaller dose of the same blend (lower vel_conf or vel_weight) moves the result towards LK
  stride 12, not past it, unless the effect changes sign.
