# Iteration log — D11 (Goal 07, direction 2): re-acquiring light carrier at stride 12 on SportsMOT

Design Note: research/designs/2026-11-13-reacquire-light-carrier.md
Plan: docs/superpowers/plans/2026-11-13-d11-reacquire.md
Dev: all 45 SportsMOT train sequences, stride 12, 12 phases, A/B. Base: results/d10_dev_base.csv
(LK stride 8 and 12); D10 reference results/d10_dev_attempt01.csv. N = 10 (OC-100). Pin rule
(owner Ruling 2026-11-13 "Goal 07 direction 2 (D11): pin rule with a MOTA margin"):
`python -m sdb.gate_stats proxy-d11 results/d10_dev_base.csv results/d11_dev_attemptNN.csv`
prints pin_ok True.

All numbers below are exploratory dev numbers.

## Attempt 01 (configs/d11_attempt01.json, sha256 426040c8…: D10 config + consist_scale 1.3, reacq_iou 0.1)
- Run: scripts/d11_attempt.sh 01 (code @ 5367ae9 for sdb/), 2026-11-13. Pass A stopped once
  (Python ValueError in flow_box, host) and pass B once (SIGSEGV in evaluation, host); both
  resumed with D11_RESUME=1 (process-log). Final: exit 0, 540 + 540 rows, metas checked,
  A == B (CSV and tracker files), sha256 cb49ee76….
- proxy-d11 against LK stride 8 (n = 45): boot lower −0.7122, t lower −0.7334, min
  leave-one-out lower −0.7632 (without v_gQNyhv8y0QY_c003), mean IDSW difference −3.836,
  mean MOTA difference −5.093 → **pin_ok False** (the MOTA condition, ≥ +1, fails; the four
  others hold).
- Diagnostics (research/diagnostics/d11_attempt_diag.py 01, output
  research/diagnostics/d11_attempt01_diag_output.txt):

  | arm | HOTA | DetA | AssA | MOTA | IDF1 | IDSW |
  |---|---|---|---|---|---|---|
  | LK stride 8 | 25.87 | 21.80 | 32.83 | −243.14 | 24.20 | 78.67 |
  | LK stride 12 | 24.45 | 20.83 | 30.74 | −248.93 | 23.29 | 81.27 |
  | D10 attempt 01 s12 | 25.51 | 21.34 | 32.62 | −248.36 | 23.85 | 74.56 |
  | D11 attempt 01 s12 | 25.44 | 21.26 | 32.53 | −248.24 | 23.95 | 74.84 |

  Paired differences of D11 attempt 01: vs LK stride 8 HOTA −0.42, DetA −0.54, MOTA −5.09
  (MOTA better on 0/45), IDSW −3.84; vs D10 attempt 01 HOTA −0.07, DetA −0.08, MOTA +0.13
  (better on 23/45), IDSW +0.28.
- Counts over the 540 jobs: Hungarian pairs 5,311,232; vetoed 992,079 (0.187); D10 snaps
  undone by the consistency check 449,836 (0.104 of non-vetoed pairs); re-acquired snaps
  16,411 (0.0038 per non-vetoed pair).
- Why re-acquisition rarely fires (research/diagnostics/d11_reacq_reasons.py, output
  research/diagnostics/d11_reacq_reasons_output.txt; 9 of 45 sequences, phase 0, no GT).
  Shares of eligible track-frames (tracks with no Hungarian pair):

  | reason | reacq_iou 0.1 | reacq_iou 0.3 |
  |---|---|---|
  | no light box (score ≥ 0.5) at IoU ≥ reacq_iou | 0.831 | 0.926 |
  | only boxes Hungarian-paired with other tracks | 0.111 | 0.042 |
  | none passes the consistency check | 0.047 | 0.026 |
  | two or more candidates | 0.001 | 0.000 |
  | the candidate overlaps another track | 0.009 | 0.005 |
  | re-acquired | 0.001 | 0.001 |

- Reading: D11 attempt 01 is D10 within noise on every metric. The consistency check undoes
  a tenth of D10's snaps without a MOTA gain, and re-acquisition is almost never reached: for
  most eligible track-frames no light box at score ≥ 0.5 is near the track at all; changing
  reacq_iou does not change that (0.3 raises the "no box" share). Which of these track-frames
  are own-person events (GT) was not measured.
