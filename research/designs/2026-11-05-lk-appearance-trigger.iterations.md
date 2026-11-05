# Iteration log — D3 (Goal 02, direction 2): LK carrier + appearance-consistency budgeted trigger

Design Note: research/designs/2026-11-05-lk-appearance-trigger.md
Plan: docs/superpowers/plans/2026-11-05-d3-lk-appearance-trigger.md
Dev data: train1 dancetrack0006, 0008, 0012, 0032, 0051. Dev base: results/d1_dev_base.csv. Budget N = 10.

## Before attempt 1, code @ 5ab694e
- Determinism: duplicate smoke trigger run on dancetrack0032 (scratch
  config, τ = 0.5, not an attempt, its HOTA not used): CSV and tracker files
  A == B (scripts/ab_check.sh), CSV sha256
  78de18a23b9ca4a4c6eb1f445f7b3c22c547b34368db5a890423f907d7029943.
  Embedding stays on CUDA.
- τ calibration (sdb.calibrate_tau --tracker lk --trigger-config
  configs/d3_attempt01.json --q 20), run twice, identical: n = 47,102
  confidences, τ = 0.811842942237854 (20th percentile of app of reported
  tracks, frames ≥ 2, phase-0 stride 16, 5 dev sequences). A label-free
  statistic; no HOTA was looked at.

## Attempt 01
- Change: none (as designed): τ = 0.811842942237854, φ = 0.25, C_max = 4,
  min_gap = 0, budget 16, ResNet-18 ImageNet, CUDA.
- Config: configs/d3_attempt01.json, sha256 a6f6a2c2552a4d5c456dd1bac1983c28f4ce9bf4244c52f5bc96a44a44a0b2c7.
- Run: scripts/d3_attempt.sh 01.
- Outcome (exploratory dev): proxy NOT met. scripts/d3_attempt.sh exit 0,
  wall 2:19; CSV and tracker files A == B (sha256
  8617d66be38f4bcf1efda106cfc6d34e8d490a607d4b8ae9a16fb59d6948adfa);
  validity ok. proxy_every_margin = an exploratory −5.825903545075526
  (bar ≥ −5); proxy_rel_gain = an exploratory 0.02650885657854715
  (bar ≥ 0.05).
- Diagnosis (research/diagnostics/d3_attempt_diag.py →
  d3_attempt01_diag_dev.txt; exploratory dev, no HOTA):
  - Under phase-0 stride 16, Spearman of app with a track's IoU to its best
    GT box: an exploratory +0.546, +0.567, +0.295, +0.142, +0.535 on
    0006, 0008, 0012, 0032, 0051; of frames since the last call: an
    exploratory −0.225, −0.292, −0.216, −0.129, −0.240. On four of five
    sequences app tracks box error more closely than elapsed time (unlike
    D1's point survival).
  - Calls of attempt 01: 305 of 319 calls fired by the rule, 9 by full
    credit; median gap 16 on every sequence. The rule is satisfied almost
    whenever credit reaches 1, so the schedule is close to a stride 16 with
    small shifts: it rarely saves credit for later.
  - Reading: the next useful change makes the rule fire less readily (τ
    lower or φ higher), i.e. a threshold change. The owner's D1 closure
    Ruling says further tuning of τ, φ or min_gap needs practice 6 adopted
    first; this goes to the owner before attempt 02.
