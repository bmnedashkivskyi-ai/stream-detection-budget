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
- Outcome (exploratory dev): proxy NOT met, very close. Code @ d8c357b; exit 0,
  A 17:50:32, B 17:51:46; A == B; validity ok. proxy_s8_diff = an exploratory
  −0.012183320062266745 (bar ≥ 0). Mean an exploratory 26.33 (stride 8 an
  exploratory 26.34, stride 12 an exploratory 25.50); above stride 8 on
  dancetrack0032 and 0051, below on 0006, 0008, 0012.
- Diagnosis (d7_attempt01_diag_dev.txt; exploratory dev): rule 17–29 calls per
  sequence, catch-up 22–52, max gap 16, no gaps ≥ 24.

## Attempt 02
- Change (from 01): B 0 → 1 (my call, OC-072).
- Reason: the label is the gain of calling now rather than later, which is
  what an early call needs; with B 0 the rule is consulted only when a call is
  due, so the model can only defer. B 1 lets it call one call ahead of pace;
  in D6 the same change from attempt 03 kept windows free of long gaps.
- Config: configs/d7_attempt02.json, sha256 886445badc383a711a11e86e011c817d444b2eb9f66095e6f091f8422a28b587.
- Run: scripts/d7_attempt.sh 02.
- Outcome (exploratory dev): proxy MET. Code @ 835a2d1; exit 0, A 17:56:58,
  B 17:58:10; CSV and tracker files A == B; validity ok (budget 12).
  proxy_s8_diff = an exploratory 0.5783660262002002 (bar ≥ 0). Mean an
  exploratory 26.92 (stride 8 an exploratory 26.34); above stride 8 on
  dancetrack0006, 0008, 0032 and 0051, below on 0012.
- Diagnosis (d7_attempt02_diag_dev.txt; exploratory dev): the rule placed 43–73
  calls per sequence (catch-up 1–15), max gap 16, no gaps ≥ 24.
- Per the Design Note and plan, attempt 02 is the first attempt meeting the
  proxy and goes to val unchanged, after a pin Ruling naming G-0015.
