# Design Note: Learned box-error predictor as the call rule of a 1-in-12 windowed schedule

Date: 2026-11-06 · Status: approved under delegation after one builder-check round (5 questions; one spec defect in θ fixed; all settled as orchestrator calls OC-055..OC-058; owner Ruling 2026-11-05 "Owner delegates closable design calls to the orchestrator"; decisions-log OC-049..OC-058)
Goal: research/goal-05-learned-call-policy.md (direction 1 of K = 2, "D6")

## Hypothesis
On DanceTrack val, with the torchvision Faster R-CNN R50-FPN v2 detector
(COCO person) and the LK tracker of `sdb/track.py`, a gradient-boosted
regressor that predicts the current box error of the tracker from cheap
per-frame features, used as the call rule of the windowed schedule at 1 in
12 (96-frame windows, 8 calls each, at most 1 + floor((n − 1)/12) calls per
sequence), gives per-sequence HOTA whose paired difference to the
8-phase-mean stride 8 has a 95% bootstrap CI lower bound above −1.

## Grounding: what was actually read or run
- Goal 05 note and Ledger Ruling 2026-11-06 "Goal 05: learned call policy,
  operating point, bar and budget".
- research/summary-2026-11-06-goals-01-04.md and the D3, D5 outcome notes
  (claim audits clear): a hand-set appearance rule did not meet the dev bar
  at 1 in 12; under phase-0 stride 16 appearance similarity correlated with
  box IoU to GT more strongly than frames since the last call on all five
  dev sequences (exploratory).
- Code: `FrameState` (`frame`, `frames_since_call`, `track_confs`,
  `track_boxes`, `track_fb`, `image_size`, `n_frames`; no track ids),
  `run_sequence` with the signal hook, `AppSignal`, `WindowedTrigger`
  (budget-generic since D5), `sdb/gate_stats.py` modes G-0013 and
  proxy-s8, `scripts/d5_attempt.sh`, commit f84aa5f.
- Data: train1 has 20 sequences, 5 are dev, 15 unused (listed in
  data_manifest/README.md); detections are cached for the 5 dev sequences
  only. scikit-learn is not installed in `.venv`.
- Not run: any feature, label or model of this note.

## Label — my call, OC-049
For a training frame t, under a tracker run with a fixed schedule, the box
error is e_t = 1 − (mean over the frame's GT boxes of the best IoU with any
reported box), 0 when the frame has no GT box. GT boxes are all rows of the
sequence's gt/gt.txt at that frame (DanceTrack has one class and no
distractor flags; the same GT TrackEval scores); reported boxes are those
in `FrameState.track_boxes` (misses == 0) (builder check; my call, OC-058).
It counts drift and missing boxes together. A call at t replaces the carried boxes by detections, so
e_t is what a call at t would most directly remove; the policy calls where
predicted e_t is high.

## Features — my call, OC-050
Computed online at frame t from `FrameState` and the D3 appearance signal,
before the call decision; nothing from the future or from GT:
frames since the last call; number of reported tracks, and that number
minus the number at the last call; appearance similarity of reported tracks
(min, mean, 10th percentile, fraction below the D3 τ 0.811842942237854);
LK forward-backward error (median over tracks of each track's median, and
max of those); crowding (max pairwise IoU among reported boxes, number of
pairs with IoU > 0.3); mean reported box height over image height; mean
box-centre displacement since the last call over box height. The last two
need the box of each track at the last call, so `FrameState` gains
`track_ids` (filled by `run_sequence`; boxes, IDs and rows unchanged,
golden test).

## Model and training — my calls, OC-051, OC-052
- Model: scikit-learn `HistGradientBoostingRegressor` (BSD-3; added to
  `.venv` and recorded in data_manifest), squared error, max_iter 200,
  learning_rate 0.1, max_leaf_nodes 15, random_state 0; deterministic on
  CPU. The fitted model is saved under `runs/` with its sha256 in the
  config; it stays out of git.
- Training data: the 15 non-dev train1 sequences. Detections cached once
  for them (GPU, as for dev, checked twice within tolerance). For each
  sequence the LK tracker runs with the AppSignal under phase-0 strides 12,
  16 and 24, logging (features, e_t) for every frame whose frames since the
  last call + 1 lies in [min_gap, max_gap] = [9, 16], the range where the
  policy's rule is consulted (call frames included as pre-call views, OC-059); frames outside it are not logged (builder
  check: stride 8 rows never fall in it and short gaps would dominate the
  fit; my call, OC-055). All rows pooled. No on-policy relabelling in
  attempt 1; a retrain on rows logged under the policy itself is an allowed
  later single change.
- Pre-registered check before any dev run (builder check; my call,
  OC-056): sequence-grouped 5-fold cross-validation on the training rows
  reports the Spearman of predicted and true e_t, and the Spearman of
  frames since the last call alone on the same rows. If the model's value
  is not at least 0.05 above the frames-since-call value, the direction
  stops before attempt 1 and goes to the owner.
- Cost (builder check; my call, OC-057): detection cache for the 15
  sequences about 16,500 frames at about 48 ms, twice (~27 min GPU);
  training logs about 50,000 tracked frames with the embedding on GPU
  (~15 min GPU); within the 10 GPU-hour budget, so no frame subsampling.

## Schedule (attempt 1) — my call, OC-053
`WindowedTrigger` with the call rule (i) replaced by "predicted e_t ≥ θ";
max gap (ii) and spaced catch-up (iii) unchanged. New config rule
`windowed_policy` with keys `budget (12), W, A, B, min_gap, max_gap,
theta, model_path, model_sha256, embed_model, embed_device`. Attempt-1
numbers, set without any dev HOTA: budget 12, W 96, A 8, B 2, min_gap 9,
max_gap 16 (D5 attempt 02/03 spacing), θ = median of the predicted e_t
over the training rows logged under phase-0 stride 12 at frames where
stride 12 calls (frames since the last call + 1 = 12): the policy calls
when the predicted error reaches what stride 12 typically has at its own
call, earlier when it rises faster and later when it rises slower (builder
check: an unconditional percentile would fire at the first frame min_gap
allows once error grows with time; my call, OC-055). Diagnostic per
attempt: calls fired by the rule, the max gap and catch-up, and gaps.

## Comparisons and dev base
`results/d5_dev_base.csv` (every, 8-phase stride 8, 12-phase stride 12,
LK) is reused unchanged; the `track_ids` addition must leave tracker output
byte-identical, which the golden test and a re-run of one stride8 phase on
one dev sequence check. On val: every, stride8, stride12 and the policy in
one invocation from one detector cache.

## Named risk
The regressor may mostly learn frames since the last call (error grows with
time on every sequence), so its calls fall near stride pace and the result
sits near stride 12, below stride 8, as D5 did. We would see it as a large
feature importance for frames since the last call, a dev Spearman of
predicted vs true e_t not above that of frames since the last call alone,
and a proxy value near the stride-12 gap (an exploratory −0.84 on dev).

## Iteration budget — my call, OC-054
- Training data: the 15 non-dev train1 sequences; dev: the 5 dev sequences,
  never used for training or for θ; val untouched until an attempt meets
  the proxy.
- N = 10 attempts, one change at a time from attempt 01 unless the logged
  reason names another base (θ, min_gap, max_gap, B, W, feature set, model
  settings, label), each committed with its reason before it runs; duplicate
  runs A/B with ≤ 4 workers; cap by `gate_stats validity --budget 12`.
- Proxy as in D5: mean T − mean S8 ≥ 0 over the 5 dev sequences
  (`gate_stats proxy-s8 results/d5_dev_base.csv results/d6_dev_attemptNN.csv`).
  First attempt meeting it goes to val unchanged; 10 without:
  `Direction-closed` negative.
- Per attempt, an exploratory dev diagnostic: Spearman of predicted vs true
  e_t, against frames since the last call alone, under phase-0 stride 12.

## Proposed Gates (committed with the plan, before attempt 1)
G-0014: the metric of G-0013 on `results/d6_val_gate.csv` (schedule names
every | stride8 | stride12 | trigger; the trigger row is the pinned policy
config), seed 20261106, bar > −1; −1000000000.0 if incomplete or if any
trigger row exceeds 1 + (frames − 1)//12 calls.

## Scope of claim
A pass licenses: "on DanceTrack val, with this detector and the LK tracker,
a gradient-boosted box-error predictor trained on 15 DanceTrack train
sequences, used to place 1 in 12 detector calls, is not worse than a fixed
stride of 8 by more than 1 HOTA point (95% CI lower bound), at a measured
extra cost of X ms per frame for features and model". It does not license
claims about other trackers, detectors, benchmarks, budgets, live streams,
or learned policies in general.

## Non-goals
- Reinforcement learning or end-to-end training on HOTA.
- Changing the tracker, the detector or the embedding.
