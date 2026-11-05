# Iteration log — D1 budgeted confidence trigger

Design Note: research/designs/2026-11-05-budgeted-confidence-trigger.md
Dev data: DanceTrack train1 dancetrack0006, 0008, 0012, 0032, 0051.
Budget: N = 10 attempts, one at a time; the first attempt meeting the
proxy goes to G-0001..G-0003 unchanged. Each entry is written and
committed before its run; its outcome line is appended after.

Proxy (dev, means of per-sequence HOTA): proxy_every_margin ≥ −5 and
proxy_rel_gain ≥ 0.05 (sdb.gate_stats proxy over results/d1_dev_base.csv
plus the attempt's CSV); `gate_stats validity` must pass first.

## τ calibration (label-free, before attempt 1)
`python -m sdb.calibrate_tau --data data/dancetrack/train1 --dets runs/dets/train1 --seqs <5 dev> --q 20`
at commit d592b7a: n = 47,102 reported-track confidences (frames ≥ 2,
phase-0 stride 16); 20th percentile = 0.546875 (= 35/64). Not 1.0, so the
fallback does not apply. No HOTA was read.

## Attempt 1
- Change: none (Design Note rule as approved).
- Config: configs/d1_attempt01.json — rule frac_low_conf, τ = 0.546875,
  φ = 0.25, C_max = 4, budget 16; sha256 761187e725c185ced9fafc1ec76b5e2279e098641fa3630b39464bcbc6e3ee47.
- Run: `python -m sdb.run_schedules --schedules trigger --trigger-config configs/d1_attempt01.json --runs runs/d1_dev/attempt01 --out results/d1_dev_attempt01.csv` on the 5 dev sequences.
- Outcome: proxy NOT met. Duplicate runs identical (sha256 838ce8b8…a4bf2;
  base A == B, c3bf577e…d9d1). validity ok. proxy_every_margin =
  -7.894970513981466 (bar ≥ -5), proxy_rel_gain = -0.05841677438426043
  (bar ≥ 0.05). Trigger below the phase-mean stride on 4 of 5 sequences;
  calls 75/56/76/38/75 vs stride-p0 76/56/76/38/76.
- Diagnosis (no HOTA computed; research/diagnostics/):
  d1_call_spacing.py: calls come in bursts (gaps ≤ 4 frames: 30, 11, 9, 7, 9
  per sequence) followed by long gaps (max 42–64; gaps ≥ 32: 15, 4, 7, 5, 7);
  most calls are fired by rule (i). d1_conf_vs_iou.py
  (d1_conf_vs_iou_dev.txt, dev GT, phase-0 stride 16): Spearman(conf, IoU)
  0.19–0.27 on four sequences, −0.08 on 0012; Spearman(frames since call,
  IoU) −0.13 to −0.29; 10–27% of tracks are below τ already on the first
  frame after a detection. Reading: a weak signal, spent in bursts that
  leave long gaps where drift grows.

## Attempt 2
- Change (one): C_max 4 → 2. Aimed at the bursts-then-long-gaps failure of
  attempt 1: at most one extra call in a burst, and the longest gap without
  a rule fire becomes 32 frames instead of 64.
- Config: configs/d1_attempt02.json — τ = 0.546875, φ = 0.25, C_max = 2,
  budget 16; sha256 13c82b3cd734b6118152bc78b395e187c13cc26fe5382483aeaf9f3885573368.
- Run: trigger only, twice (A → results/d1_dev_attempt02.csv,
  B → runs/d1_dev/check/d1_dev_attempt02_B.csv), 4 workers; accepted only if
  A == B; proxy over results/d1_dev_base.csv + attempt CSV.
- Outcome: proxy NOT met. A == B (sha256 df068346…a0e3), validity ok.
  proxy_every_margin = -7.664520224737718, proxy_rel_gain =
  -0.04895785569593229. Trigger above the phase-mean stride on 1 of 5
  sequences (0051: 25.33 vs 24.51). Small gain over attempt 1; the
  timing fix alone does not close the gap.

## Attempt 3
- Change (one): rule (i) may fire only when the gap since the last call is
  at least 8 frames (new optional key min_gap = 8; full-credit calls not
  affected). Aimed at attempt 1's diagnosis that 10–27% of tracks are below
  τ on the first frame after a detection: the rule fires right after a
  fresh detection on persistently low-texture tracks, spending calls when
  boxes are freshest. With C_max = 2, calls fall 8–32 frames apart.
- Code: sdb/trigger.py min_gap (default 0 keeps attempts 1–2 unchanged),
  tests in tests/test_trigger.py.
- Config: configs/d1_attempt03.json — τ = 0.546875, φ = 0.25, C_max = 2,
  min_gap = 8, budget 16; sha256 8d6fd36f3ad0855cf258db508d37066016ffc7683289cf25438cd4f4dbd20acd.
- Run: scripts/d1_attempt.sh 03 (A, B, compare, validity, proxy).
- Outcome: proxy NOT met. A == B (sha256 21958181…a821), validity ok.
  proxy_every_margin = -6.662788371130102, proxy_rel_gain =
  -0.007841395474176656. Trigger above the phase-mean stride on 2 of 5
  sequences (0008, 0032).
- Diagnosis after attempt 3 (research/diagnostics/d1_signal_candidates.py,
  output d1_signal_candidates_dev.txt; dev GT, phase-0 stride 16, no HOTA):
  Spearman with box IoU — frames since call −0.13 to −0.29 on all five;
  point-survival confidence +0.19 to +0.27 on four, −0.08 on 0012; median
  FB error −0.26 to +0.03; crowding (max IoU with another track) −0.05 to
  −0.22. No exposed per-track signal predicts box error better than the
  elapsed time a fixed stride already spaces evenly. Trend over attempts
  1→3 (rel. gain −5.8% → −4.9% → −0.8%) follows how stride-like the call
  spacing became.
