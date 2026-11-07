# Outcome: D7 (Goal 05, direction 2), learned call-gain predictor at 1 in 12

Date: 2026-11-07 · Status: closed negative, G-0015 failed on DanceTrack val
(Ledger `Gate-evaluated` 2026-11-06 G-0015 — failed; `Direction-closed`
2026-11-06 "D7 (Goal 05, direction 2): negative, G-0015 failed on DanceTrack
val"; results-critique blocking (claims), wording accepted by the owner,
Ruling 2026-11-07 "Owner accepts the critic's wording for G-0015")

## What was run
A gradient-boosted regressor (scikit-learn HistGradientBoostingRegressor, D6
settings and 13 features) was trained on 15 DanceTrack train1 sequences to
predict the call gain g_t: the mean box error over the next 4 frames when a
stride-16 phase defers its call at t, minus the same under the phase that
calls at t. It drove the 96-frame windowed schedule at 1 in 12 (8 calls per
window, at most 1 + floor((n − 1)/12) calls per sequence) with D6 attempt 03's
settings. Two of ten dev attempts ran on the 5 dev sequences; attempt 02
(B 1) met the dev proxy and was pinned (Ruling "D7 attempt 02 pinned for
G-0015 on DanceTrack val"). DanceTrack val (25 sequences, disjoint from the
dev and training sequences) was then downloaded, its detections cached twice
(`sdb.compare_dets`: all 25 sequences with maximum box and score differences
of 0.0, recorded in data_manifest/README.md, "Val detections (G-0015)"), and every frame, 8-phase stride 8, 12-phase stride 12 and the
pinned policy were run twice with byte-identical outputs
(`results/d7_val_gate.csv`).

## Gate result
G-0015, lower bound of the 95% paired bootstrap CI of per-sequence policy −
8-phase stride 8 HOTA on val: −1.862405259168091 against the bar > −1;
failed. A blind recompute by a fresh subagent gave the same value
(research/gates/G-0015.toml).

## Reading (results critique, wording accepted by the owner)
On val, non-inferiority within 1 HOTA point is not shown. The policy is worse
than the 8-phase stride 8 (95% CI of the mean difference [−1.86, −0.51]), but
being worse by more than 1 point is not shown. An advantage over the 12-phase
stride 12 at about the same call count is not shown (mean difference +0.15,
95% CI [−0.40, +0.63]). These intervals cover sequence sampling only: there is
one deterministic run and one trained model, so no seed variance enters them.

## Dev results (exploratory, 5 train sequences, not gate evidence)

| Attempt | Change | Policy − stride 8 (HOTA points) |
|---|---|---|
| 01 | as designed (B 0) | an exploratory −0.012 |
| 02 | B 1 | an exploratory +0.578 |

The pinned dev result is best of 2 D7 attempts after 7 in D6. Selection on 5
sequences is the most likely reason dev and val disagree; the data cannot
separate it from a difference between dev and val.

## Training (exploratory, training sequences only)
Sequence-grouped 5-fold CV Spearman of predicted vs true g_t an exploratory
0.369, against an exploratory 0.056 for frames since the last call alone
(`results/d7_train_report_01.json`); the pre-registered stop did not fire.

## What this does not show
Anything about learned call policies or call-gain prediction in general,
other label horizons than 4 frames, other schedules or settings, budgets,
detectors, trackers, benchmarks, or live streams.

## Next
Goal 05 has reached K = 2; a concept review is due before anything else
opens or runs.
