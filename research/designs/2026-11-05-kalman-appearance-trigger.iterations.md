# Iteration log — D2 (Goal 02, direction 1): Kalman + appearance budgeted trigger

Design Note: research/designs/2026-11-05-kalman-appearance-trigger.md
Plan: docs/superpowers/plans/2026-11-05-d2-kalman-appearance-trigger.md
Dev data: train1 dancetrack0006, 0008, 0012, 0032, 0051. Budget N = 10 attempts.

## Before attempt 1 (plan Task 4)

### Step 1 — determinism (OC-014), 2026-11-05, code @ 9e1c902
- GPU embedding of the score ≥ 0.5 detection crops of the first 50 frames
  of dancetrack0006 in two separate processes
  (research/diagnostics/d2_embed_determinism.py): 493 crops, A == B,
  sha256 00eedf2c43e76c32ff2b739b91a9f70a08999d5cdf63ee0de00f1c3cb0f78bda.
- Duplicate smoke trigger run on dancetrack0032 (scratch config, τ = 0.5,
  not an attempt), `--tracker kalman --schedules trigger`: CSV and tracker
  files A == B (scripts/ab_check.sh), CSV sha256
  135bab37491bc942937a51a7ce48943a4b5b64f33b539a9321198e35273c2fc7.
  Its HOTA is an implementation smoke output; it is not used for any
  choice and is not reported.
- Outcome: the embedding stays on CUDA; no fallback needed.

### Steps 2–4 — Kalman baselines and stop checks, 2026-11-05, code @ 6e800d4
- scripts/d2_baselines.sh, exit 0, wall 1:40: baseline curve and dev base,
  each run twice, CSV and tracker files A == B (scripts/ab_check.sh).
  sha256 results/d2_baseline_curve_train_dev.csv
  8cba0534ae4d52d29409cd839a22e2a35fe283ade0f7dd441b09a40384ecfa1f (A = B);
  results/d2_dev_base.csv
  27e04d6b9314e45b3d5537281de61cc5c09a9cd919ac29681c3f691e597e919c (A = B).
- Stop checks (research/diagnostics/d2_stop_checks.py →
  research/diagnostics/d2_stop_checks_dev.txt), exploratory dev values:
  an exploratory E = 25.633 (Kalman every frame, mean of per-sequence
  HOTA) against the bar 28.84 → FAIL (OC-013a); an exploratory S = 16.307
  (Kalman 16-phase stride 16) against the bar 22.36 → FAIL (OC-013b); an
  exploratory E ≥ 1.05·S → ok (OC-010).
- Combined-sequence baseline curve (exploratory dev, HOTA / DetA / AssA):
  every frame an exploratory 25.7 / 57.8 / 11.6; stride 16 phase 0 an
  exploratory 16.0 / 41.2 / 6.4 (results/d2_baseline_curve_train_dev.csv).
- Outcome: the OC-013 stop fires. Per the Design Note, the direction stops
  before attempt 1 and goes to the owner. τ is not calibrated; no attempt
  has run.
