# Outcome: D6 (Goal 05, direction 1), learned box-error predictor as the call rule at 1 in 12

Date: 2026-11-06 · Status: closed negative on the dev proxy (Ledger
`Direction-closed` 2026-11-06 "D6 (Goal 05, direction 1): negative on the
dev proxy"; owner Ruling "D6: one more substantive attempt, then decide")

## What was run
A gradient-boosted regressor (scikit-learn HistGradientBoostingRegressor)
predicting the tracker's current box error e_t (1 − mean over ground-truth
boxes of the best IoU with a reported box) from 13 online features of the LK
tracker's state and the ImageNet ResNet-18 appearance signal, trained on the
15 DanceTrack train1 sequences outside the dev set, was used as the call rule
of the 96-frame windowed schedule at 1 in 12 (8 calls per window, at most
1 + floor((n − 1)/12) calls per sequence). Seven of the ten allowed attempts
ran, one change at a time, on the 5 dev sequences (dancetrack0006, 0008,
0012, 0032, 0051), against `results/d5_dev_base.csv` (every frame, 8-phase
stride 8, 12-phase stride 12). Training rows and every attempt were computed
twice and accepted only when byte-identical; each attempt met the call cap.
DanceTrack val was not downloaded or scored, so it remains unspent, and
G-0014 has no result.

## Training (exploratory, training sequences only)
Sequence-grouped 5-fold cross-validation on the training rows: Spearman of
predicted vs true e_t an exploratory 0.667 for the first model and an
exploratory 0.650 for the on-policy model of attempt 07, against an
exploratory 0.121 and 0.108 for frames since the last call alone on the same
rows (`results/d6_train_report_01.json`, `results/d6_train_report_02.json`).
The pre-registered stop (model below frames since the last call + 0.05) did
not fire.

## Dev proxy results (exploratory, 5 train sequences, not gate evidence)
From `python -m sdb.gate_stats proxy-s8 results/d5_dev_base.csv
results/d6_dev_attemptNN.csv`; bar: mean policy HOTA − mean 8-phase stride 8
HOTA ≥ 0.

| Attempt | Change | Policy − stride 8 (HOTA points) | Mean policy HOTA |
|---|---|---|---|
| 01 | as designed (fixed θ 0.3798, B 2, min_gap 9, max_gap 16) | an exploratory −1.16 | an exploratory 25.18 |
| 02 | 01 with θ the 0.7-quantile of the sequence's own predictions | an exploratory −0.86 | an exploratory 25.48 |
| 03 | 02 with B 0 | an exploratory −0.13 | an exploratory 26.21 |
| 04 | 03 with B 1 | an exploratory −0.21 | an exploratory 26.13 |
| 05 | 03 with quantile 0.5 | an exploratory −0.52 | an exploratory 25.82 |
| 06 | 03 with max_gap 20 | an exploratory −0.49 | an exploratory 25.85 |
| 07 | 03 with the model retrained on stride rows plus rows under the attempt-03 policy | an exploratory −0.21 | an exploratory 26.13 |

No attempt met the bar, so no attempt went to val. The best attempt (03, best
of 7) was short of it. From the dev base: stride 8 an exploratory 26.34,
stride 12 an exploratory 25.50 (same call count as the policy). Attempts
03–07 each had a higher 5-sequence mean than the 12-phase stride 12 and a
lower one than the 8-phase stride 8; per sequence, values moved by up to an
exploratory 4.1 points between these attempts (dancetrack0008 an exploratory
25.56–29.66), and no noise estimate for a 5-sequence mean was computed.

## What the diagnosis showed (exploratory dev diagnostics)
From `research/diagnostics/d6_attemptNN_diag_dev.txt` (dev GT used only for
diagnosis):
- At the frames where the rule was consulted, the Spearman of predicted vs
  true e_t was an exploratory 0.38–0.82 per sequence across the seven
  attempts, against an exploratory −0.46 to 0.19 for frames since the last
  call.
- Attempts 01 and 02 (B 2) had an exploratory 11 and 7 gaps of 24 frames or
  more between calls over the five sequences; attempts 03–07 (B 0, or B 1 in
  04) had an exploratory 0. That B 2 let the rule run ahead of stride-12 pace
  so that windows ran out of calls early and then waited is an untested
  explanation: the diagnostic does not record window allowances.

## Compute of the signal (exploratory dev, attempts 01 and 07, mean ms per frame)
From `results/d6_dev_attempt01.csv.timing.json` and
`results/d6_dev_attempt07.csv.timing.json`: crop + embedding an exploratory
9.8–16.7 ms, JPEG decode an exploratory 3.2–4.4 ms, LK flow an exploratory
11.8–24.5 ms per sequence on every frame. The features and the model's
prediction were not timed separately.

## What this does not show
Whether this policy is non-inferior to stride 8 on DanceTrack val: val was
not run. Anything about other labels, features, models, budgets, trackers,
detectors or benchmarks, or live streams (the last window is sized with the
sequence length).

## Next
Goal 05 has one direction left (K = 2); the owner decides whether to open it
or to hold a concept review.
