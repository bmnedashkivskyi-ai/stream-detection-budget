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
