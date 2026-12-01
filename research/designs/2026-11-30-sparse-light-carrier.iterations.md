# D18 iteration log (research/designs/2026-11-30-sparse-light-carrier.md)

Pin rule: `.venv/bin/python -m sdb.gate_stats proxy-d18 results/d10_dev_base.csv
results/d18_dev_attemptNN.csv` prints pin_ok True (OC-144). The first attempt that passes is
pinned; none after it is run. Attempts change one thing, one light frame per interval (OC-145).

All numbers below are exploratory dev numbers.

## Attempt 01 (configs/d18_attempt01.json, sha256 1d4b0492…: light_at [6], D10 keys otherwise)
- Run: `scripts/d18_attempt.sh 01` (code @ d2d43ab), 2026-11-30 14:23 to 18:00 UTC, 3 h 36 min for
  A and B, no host failure. Final: exit 0, 540 rows, A == B (CSV and tracker files), sha256
  64600bfd….
- proxy-d18 against LK stride 8 (n = 45): hota_ci_lower −1.1286126351046766, idsw_mean
  0.8453703703703693, time_cand 6.612311708606076, time_base 8.350347650692747, time_diff
  −1.7380359420866733 → **pin_ok False** (HOTA bound and IDSW fail; time holds).
- Diagnostics (research/diagnostics/d18_attempt_diag.py 01, output
  research/diagnostics/d18_attempt01_diag_output.txt), mean difference [95% CI], sequences better:
  - against LK stride 8: HOTA −0.994 [−1.129, −0.852], 1/45; DetA −0.719; AssA −1.415; MOTA −5.241;
    IDSW +0.845 [−0.201, +2.056], fewer on 24/45;
  - against LK stride 12: HOTA +0.424 [+0.277, +0.577], 39/45; IDSW −1.750, fewer on 28/45;
  - against D10: HOTA −0.634 [−0.966, −0.320]; IDSW +4.961 [+2.359, +7.815].
  - light frames 28,529 of 342,888 (0.0832); snap pairs per light frame 16.36 (D10: 5,375,364 snap
    pairs over its non-call frames, results/d15_dev_d10.csv.timing.json).
- Reading: one light frame recovers part of D10's gain over LK stride 12 (HOTA +0.42 of +1.06) but
  not enough for the HOTA bound or IDSW.

## Attempt 02 (configs/d18_attempt02.json: light_at [9]; OC-147, logged before the run)
- Run: `scripts/d18_attempt.sh 02`, 2026-11-30 18:01 to 21:42 UTC, 3 h 41 min for A and B, no host
  failure. Final: exit 0, 540 rows, A == B, sha256 aa557bcc….
- proxy-d18: hota_ci_lower −1.2274429186609928, idsw_mean 2.460185185185186, time_cand
  6.600070120954603, time_base 8.350347650692747, time_diff −1.7502775297381454 → **pin_ok False**.
- Diagnostics (research/diagnostics/d18_attempt02_diag_output.txt):
  - against LK stride 8: HOTA −1.095 [−1.227, −0.961], 0/45; IDSW +2.460 [+0.959, +4.155], fewer on
    21/45;
  - against LK stride 12: HOTA +0.322 [+0.233, +0.417]; IDSW −0.135 [−0.420, +0.131];
  - light frames 28,259 of 342,888 (0.0824); snap pairs per light frame 15.65.
- Reading: later in the interval is worse on both conditions than attempt 01's frame 6; OC-147's
  reason did not hold.

## Attempt 03 (configs/d18_attempt03.json: light_at [4]; OC-148, logged before the run)
- Run: `scripts/d18_attempt.sh 03`, 2026-11-30 21:42 to 2026-12-01 02:10 UTC, 4 h 28 min for A and B,
  no host failure. Final: exit 0, 540 rows, A == B, sha256 23569c1f….
- proxy-d18: hota_ci_lower −1.1950129830207619, idsw_mean 0.12129629629629643, time_cand
  6.620472767040391, time_base 8.350347650692747, time_diff −1.7298748836523594 → **pin_ok False**.
- Diagnostics (research/diagnostics/d18_attempt03_diag_output.txt):
  - against LK stride 8: HOTA −1.066 [−1.195, −0.935], 0/45; IDSW +0.121 [−0.763, +1.174], fewer on
    26/45;
  - against LK stride 12: HOTA +0.351 [+0.193, +0.512]; IDSW −2.474 [−3.726, −1.343];
  - light frames 28,709 of 342,888 (0.0837); snap pairs per light frame 16.88.

## Budget spent
Three attempts, none pinned: each failed the HOTA CI bound (−1.13, −1.23, −1.20), and attempts 01
and 03 also failed IDSW (+0.85, +0.12; attempt 02 +2.46); the time condition held in all three.
D18 closes negative on the dev pin rule; MOT17 train is not used and G-0041, G-0042, G-0044 stay
without a result.
