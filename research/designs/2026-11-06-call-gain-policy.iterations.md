# Iteration log — D7 (Goal 05, direction 2): learned call-gain predictor at 1 in 12

Design Note: research/designs/2026-11-06-call-gain-policy.md
Plan: docs/superpowers/plans/2026-11-06-d7-call-gain.md
Training: 15 non-dev train1 sequences. Dev: dancetrack0006, 0008, 0012, 0032, 0051. Dev base: results/d5_dev_base.csv. Budget N = 10. Proxy: mean T − mean S8 ≥ 0 (`python -m sdb.gate_stats proxy-s8`).

## Training (Task 2)
- scripts/d7_train.sh 01 (code @ 90c785a): gain rows logged twice under the 16
  phases of stride 16 (A log 16:57, B log 17:48), A == B (sha256
  2a6e8e5331c4756001c3359a565863be95324e4671757ecd3620a923cb3aac44), 49,287 rows.
- results/d7_train_report_01.json: grouped 5-fold CV Spearman of predicted vs
  true g_t an exploratory 0.369 against an exploratory 0.056 for frames since
  the last call alone; pre-registered stop not triggered. Warm-up θ
  0.12890556950403997 (median prediction over all rows). Model
  runs/policy/model_d7_01.joblib, sha256
  b4bb1b623f426bde0ef2670ab9ebe6d0728e16a52d70b42b864a7a23d9f07923.

## Attempt 01
- Change: none (as designed): D6 attempt-03 schedule (budget 12, W 96, A 8,
  B 0, min_gap 9, max_gap 16, theta_quantile 0.7, theta_warmup 20) with the D7
  model.
- Config: configs/d7_attempt01.json, sha256 19623927d5583c68f6a2486d4a39fa0e71cad6dd914ad43ae58678b18d21b940.
- Run: scripts/d7_attempt.sh 01.
