# Iteration log — D6 (Goal 05, direction 1): learned box-error predictor as the call rule at 1 in 12

Design Note: research/designs/2026-11-06-learned-call-policy.md
Plan: docs/superpowers/plans/2026-11-06-d6-learned-policy.md
Training: 15 non-dev train1 sequences. Dev: dancetrack0006, 0008, 0012, 0032, 0051. Dev base: results/d5_dev_base.csv. Budget N = 10. Proxy: mean T − mean S8 ≥ 0 (`python -m sdb.gate_stats proxy-s8`).

## Training (Task 3)
- Detections for the 15 training sequences cached twice; all 15 MATCH
  (max_dbox 0.0, max_dscore 0.0); sha256 in data_manifest/README.md.
- scripts/d6_train.sh 01 (code @ 6384f06): training rows logged twice under
  phase-0 strides 12, 16, 24, rows A == B (sha256
  b4f1c3a54064a33285ce1db5ed64a31fa3f3ec34264b422844f6883ef886128a), 19,335
  rows from 15 sequences.
- Report results/d6_train_report_01.json: grouped 5-fold CV Spearman of
  predicted vs true e_t an exploratory 0.667 against an exploratory 0.121 for
  frames since the last call alone on the same rows; pre-registered stop
  (model < feature 1 + 0.05) not triggered. θ = 0.3798116575277932 (median
  prediction over 1,379 stride-12 call-frame rows). Model
  runs/policy/model_01.joblib, sha256
  45614471fb4d909eb4a2cde950deda0317e9dc8765cd9fa6d55e5502ef3e408b (not in git).

## Attempt 01
- Change: none (as designed): budget 12, W 96, A 8, B 2, min_gap 9, max_gap 16,
  θ 0.3798116575277932, model_01.
- Config: configs/d6_attempt01.json, sha256 3c70db321fa849002cfaeaef48c5712b37afe6aafb3fb2eca62c84b7466da517.
- Run: scripts/d6_attempt.sh 01.
