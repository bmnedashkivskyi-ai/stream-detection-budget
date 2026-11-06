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
- Outcome (exploratory dev): proxy NOT met. Code @ 49c28eb; exit 0, A 11:20:38,
  B 11:21:56; CSV and tracker files A == B (sha256
  480cd2dcd472c33a437481dfdebf706120c1bd34ab7d783301baf7fa3660dd73); validity ok
  (budget 12). proxy_s8_diff = an exploratory −1.1557244910276374 (bar ≥ 0).
  Mean trigger HOTA an exploratory 25.18, below the 12-phase stride 12 (an
  exploratory 25.50); dancetrack0032 an exploratory 23.16 against an
  exploratory 26.75 for stride 12.
- Diagnosis (research/diagnostics/d6_attempt_diag.py → d6_attempt01_diag_dev.txt;
  exploratory dev, dev GT for diagnosis only): over the frames where the rule
  was consulted, the Spearman of predicted vs true e_t was an exploratory
  0.494–0.802 per sequence, against an exploratory −0.097–0.187 for frames
  since the last call. The predictor ranks error well, but θ is a level: on
  dancetrack0032 and 0051 predicted error is above θ at almost every consulted
  frame (rule 48 of 50 and 82 of 100 calls), so calls come at the minimum gap
  until the window's allowance is gone and the window then waits (5 and 4 gaps
  of ≥ 24 frames).

## Attempt 02
- Change (from 01): θ becomes relative to the sequence (my call, OC-061): new
  optional config keys theta_quantile 0.7 and theta_warmup 20. For the first 20
  frames where the rule is consulted the fixed θ of attempt 01 is used; after
  that the rule fires when the prediction is at least the 0.7-quantile of all
  predictions made at consulted frames of this sequence so far (current one
  included). Code: PolicyTrigger and the windowed_policy parser (tests first,
  TDD; 266 passed).
- Reason: attempt 01's predictor ranks error well within each sequence
  (exploratory Spearman 0.49–0.80) but its fixed level θ fires at almost every
  consulted frame on hard sequences, spending each window early; a quantile of
  the sequence's own predictions keeps the rule selective on every sequence.
  0.7 so that the rule fires on about 3 in 10 consulted frames, leaving the
  rest of each window's allowance to max gap and catch-up spacing.
- Config: configs/d6_attempt02.json, sha256 e15ca3c4e7ba4210825de47818241a1d0bde44e1f0c96db0b499edd1def5e378.
- Run: scripts/d6_attempt.sh 02.
- Outcome (exploratory dev): proxy NOT met. Code @ 8614035; exit 0, A 11:29:46,
  B 11:30:59; A == B; validity ok. proxy_s8_diff = an exploratory
  −0.8603900145365451 (bar ≥ 0). Mean trigger HOTA an exploratory 25.48, about
  the 12-phase stride 12 (an exploratory 25.50); dancetrack0032 rose to an
  exploratory 25.98, dancetrack0008 fell to an exploratory 25.67.
- Diagnosis (d6_attempt02_diag_dev.txt; exploratory dev): the rule still fired
  62–80 of the calls per sequence, median gap 10 on every sequence, 7 gaps of
  ≥ 24 frames: a selective rule consulted from gap 9 on still runs ahead of the
  stride-12 pace (borrowing up to B = 2), so windows run dry before their end.

## Attempt 03
- Change (from 02): B 2 → 0 (my call, OC-062).
- Reason: with no borrowing the rule may call only when the window is at or
  behind stride-12 pace, so windows cannot run dry; the model then only moves
  each call within the gap range the pace allows, earlier or later, instead
  of spending calls early.
- Config: configs/d6_attempt03.json, sha256 c868b9f1232b3aadad17b7ca93d7f7b5503f89617f2cb5a829b10add4e9994d2.
- Run: scripts/d6_attempt.sh 03.
- Outcome (exploratory dev): proxy NOT met, close. Code @ 74e5b74; exit 0,
  A 11:36:16, B 11:37:28; A == B; validity ok. proxy_s8_diff = an exploratory
  −0.12958705425468864 (bar ≥ 0). Mean trigger HOTA an exploratory 26.21,
  above the 12-phase stride 12 (an exploratory 25.50); above stride 8 on
  dancetrack0032 and 0051, below on 0006 (by an exploratory 0.03), 0008, 0012.
- Diagnosis (d6_attempt03_diag_dev.txt; exploratory dev): no gaps of ≥ 24
  frames, max gap 16 everywhere, median 11–12; the rule placed 18–30 calls per
  sequence, max gap 11–26 and catch-up 21–54; the rule was consulted only 37–98
  times per sequence (only when at or behind pace).

## Attempt 04
- Change (from 03): B 0 → 1 (my call, OC-063).
- Reason: attempt 03 removed dry windows but leaves the model no way to call
  early when error is high (the rule is consulted only at or behind pace, and
  most calls come from catch-up); one call of borrowing lets it call early
  once per window while bounding how dry a window can run.
- Config: configs/d6_attempt04.json, sha256 7c972d5d340bf82f4663f49b12fd37ff7d03fbaf4541a1b383b6c0cb10a26b16.
- Run: scripts/d6_attempt.sh 04.
- Outcome (exploratory dev): proxy NOT met, close. Code @ 099b69c; exit 0,
  A 11:42:51, B 11:44:04; A == B; validity ok. proxy_s8_diff = an exploratory
  −0.2099652185336076 (bar ≥ 0). Mean trigger HOTA an exploratory 26.13 (03:
  an exploratory 26.21); per sequence the two attempts differ by up to an
  exploratory 2.3 points (dancetrack0032 down, 0008 up).
- Diagnosis (d6_attempt04_diag_dev.txt; exploratory dev): no gaps of ≥ 24, max
  gap 16, median 11–12; the rule now placed 38–78 calls per sequence (catch-up
  2–18).

## Attempt 05
- Change (from 03, named base): theta_quantile 0.7 → 0.5 (my call, OC-064).
- Reason: in 03 (B = 0) most calls came from catch-up (21–54 per sequence) and
  the rule placed 18–30; a lower quantile lets the model take the call when it
  is due more often instead of deferring it to catch-up, while B = 0 still
  keeps windows from running dry.
- Config: configs/d6_attempt05.json, sha256 10414f1932e613eb4770152f322b1bfe5998ccf167b1f6d2f937e2102a01905e.
- Run: scripts/d6_attempt.sh 05.
- Outcome (exploratory dev): proxy NOT met. Code @ f5862b9; exit 0, A 11:49:17,
  B 11:50:28; A == B; validity ok. proxy_s8_diff = an exploratory
  −0.5203421883070973 (bar ≥ 0). Mean an exploratory 25.82; dancetrack0008 an
  exploratory 25.56 (03: an exploratory 27.54, 04: an exploratory 29.66).
- Diagnosis (d6_attempt05_diag_dev.txt; exploratory dev): rule 21–40 calls per
  sequence, catch-up 19–49, max gap 16, no gaps ≥ 24.

## Attempt 06
- Change (from 03, named base): max_gap 16 → 20 (my call, OC-065).
- Reason: with B = 0 the model's only freedom is to defer a due call; a
  maximum gap of 16 caps deferral at 4 frames past stride-12 pace. 20 lets it
  wait longer through calm stretches, with catch-up spacing still spending the
  window's allowance.
- Config: configs/d6_attempt06.json, sha256 15c1743dc24a3384d9fda2f6b2c73c1903a68da1c5fa850262f8ac4dba50909c.
- Run: scripts/d6_attempt.sh 06.
- Outcome (exploratory dev): proxy NOT met. Code @ e2035f7; exit 0, A 11:55:37,
  B 11:56:49; A == B; validity ok. proxy_s8_diff = an exploratory
  −0.4878848901300614 (bar ≥ 0). Mean an exploratory 25.85.
- Diagnosis (d6_attempt06_diag_dev.txt; exploratory dev): median gap fell to
  9–11 with max 20: catch-up placed 27–56 calls per sequence, packing them
  after long deferrals.

## Reading after 6 of 10 (exploratory dev)
Proxy values: 01 an exploratory −1.16, 02 −0.86, 03 −0.13, 04 −0.21, 05 −0.52,
06 −0.49. The change that mattered was stopping windows from running dry
(02 → 03, B = 0); attempts 03–06 have 5-sequence means of an exploratory
25.82–26.21, each above the 12-phase stride 12 mean (an exploratory 25.50) and
below the 8-phase stride 8 mean (an exploratory 26.34). Per-sequence values
move by up to about 2–4 points between these attempts (dancetrack0008 an
exploratory 25.56–29.66), so differences between 03–06 are not separable from
schedule-to-schedule variation on 5 sequences; no noise estimate for the mean
was computed. The predictor ranks within-sequence error well in every attempt
(exploratory Spearman 0.38–0.82 at consulted frames).

## Attempt 07 (owner Ruling "D6: one more substantive attempt, then decide")
- Change (from 03, named base): the model is retrained on the stride rows plus
  rows logged under the attempt-03 policy itself on the same 15 training
  sequences (on-policy retraining; my call on the form, OC-066). Code:
  `policy_log --policy-config` (rows under a windowed_policy config, stride
  column 0) and `policy_train --rows` with several files (tests first; 269
  passed). Script: scripts/d6_train_onpolicy.sh configs/d6_attempt03.json 02
  → runs/policy/model_02.joblib, results/d6_train_report_02.json; the
  attempt-07 config is attempt 03's with model_02's path, sha256 and θ (θ is
  used only for the 20 warm-up consulted frames).
- Reason: the model was trained only on fixed-stride tracker states, while the
  policy runs on its own call pattern; rows from the policy's own states match
  what it sees at decision time.
- Run: after training, scripts/d6_attempt.sh 07. If the proxy is not met, D6
  closes (owner Ruling).
- Training (code @ f6bb98e): on-policy rows A == B (sha256
  0b41971921dc216160a2fbd4e93babe6fd37592db943769bbe565656d855d9d8), 24,792 rows
  in total with the stride rows. results/d6_train_report_02.json: grouped CV
  Spearman an exploratory 0.650 against an exploratory 0.108 for frames since
  the last call; stop not triggered; θ 0.37721229543612106; model_02 sha256
  2fceb89a6b3b94cc8bd152bc4f4bcf43b3983dc074f57666bbe2130e57d010f1.
- Config: configs/d6_attempt07.json, sha256 6bc4f6a969d523001e50945ea6e08ff6406eadd3fd2f06756c4a7c84bbc6d59f.
- Outcome (exploratory dev): proxy NOT met. Code @ cf1d1ab; exit 0, A 12:31:52,
  B 12:33:02; A == B; validity ok. proxy_s8_diff = an exploratory
  −0.21079027916163184 (bar ≥ 0). Mean an exploratory 26.13.
- Diagnosis (d6_attempt07_diag_dev.txt; exploratory dev): call sources and gaps
  as in attempt 03 (rule 20–31, catch-up 20–53, max gap 16, no gaps ≥ 24);
  Spearman of predicted vs true e_t at consulted frames an exploratory
  0.43–0.78.
- Per the owner Ruling "D6: one more substantive attempt, then decide", D6
  closes after attempt 7 of 10.
