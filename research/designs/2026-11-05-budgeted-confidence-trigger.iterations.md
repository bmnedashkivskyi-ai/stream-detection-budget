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
- Outcome: (appended after the run)
