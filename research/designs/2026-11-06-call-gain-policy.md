# Design Note: Learned call-gain predictor (error growth if the call is deferred) at 1 in 12

Date: 2026-11-06 · Status: approved under delegation after one builder-check round (6 questions; one spec defect in the label fixed: its second term was constant within a segment; all settled as orchestrator calls OC-067..OC-071; decisions-log)
Goal: research/goal-05-learned-call-policy.md (direction 2 of K = 2, "D7")

## Negatives this direction is designed around
D6 (research/designs/2026-11-06-learned-call-policy.outcome.md, claim audit
clear): a regressor of the *current* box error e_t ranked within-sequence
error well (exploratory Spearman 0.38–0.82 at consulted frames), and with no
borrowing (B 0) and a sequence-relative threshold its schedules had 5-sequence
means above the 12-phase stride 12 but below the 8-phase stride 8 (best of 7
an exploratory −0.13 against stride 8). Current error says how bad boxes are,
not how much a call now gains over a call a few frames later; a scene that is
hard for the detector too has high e_t whether or not a call is made. D7
changes only the label to the deferral cost, keeping D6's best schedule.

## Hypothesis
On DanceTrack val, with the same detector, LK tracker, features, model family
and D6 attempt-03 schedule (96-frame windows, 8 calls, B 0, min_gap 9,
max_gap 16, sequence-relative threshold q 0.7 after 20 consulted frames), a
regressor trained to predict the call gain g_t gives per-sequence HOTA whose
paired difference to the 8-phase-mean stride 8 has a 95% bootstrap CI lower
bound above −1.

## Label — my call, OC-067 (revised after the builder check)
The label compares, frame for frame, calling at t with not calling at t.
For each training sequence the LK tracker runs under all 16 phases of stride
16 (phase p calls frames 1, 1 + p, 1 + p + 16, …). Every frame t ≥ 2 is a
call frame in exactly one phase p*(t). For a frame t that phase p does not
call, with frames since p's last call + 1 = gap and no call of p in
t + 1 … t + H (H = 4):

  g_t(p) = mean(e^p_{t+1}, …, e^p_{t+H}) − mean(e^{p*}_{t+1}, …, e^{p*}_{t+H})

with e^q_s D6's box error of phase q's reported boxes at frame s. The first
term is the error if the call is deferred (p), the second if a call is made
at t (p*), over the same frames. The histories before t differ between p and
p* (p* last called at t − 16), which this label accepts. Labelled rows are
those with gap in [9, 11] (the gaps for which p makes no call in
t + 1 … t + 4 at stride 16); the features are p's online features at t, as
in D6. (Builder check: the first draft subtracted the error after p's own
last call, which is constant within a segment; my call, OC-067.)

## Training — my calls, OC-068..OC-071
- Rows: the 15 non-dev train1 sequences, all 16 phases of stride 16 with
  the AppSignal, rows as above, logged twice (A == B). A separate logger
  module (`sdb/gain_log.py`) buffers each phase's e series and labels after
  the 16 runs of a sequence; rows files keep D6's columns (X, y, seq,
  stride, gap, is_call) with y = g_t and stride = 16, so `policy_train` and
  the diagnostics read them; D6 behaviour stays byte-identical (OC-068).
- Cost: 240 tracker runs with the embedding per pass (~1–1.5 h wall at 4
  workers), twice; within the GPU budget (OC-069).
- Same 13 features, same model and settings as D6. Pre-registered stop as
  D6 (grouped 5-fold CV Spearman of predicted vs true g_t ≥ Spearman of
  frames since the last call vs g_t + 0.05); if it fires, work stops and the
  owner decides; no fallback attempt (OC-070).
- θ for the 20 warm-up consulted frames: median predicted g_t over all
  labelled training rows (`policy_train --theta-all`, a new option; the D6
  default is unchanged) (OC-071).
- No control re-run of D6 attempt 03; pass/fail on the proxy as D6, and the
  diagnostics report rule vs max-gap vs catch-up call counts per attempt
  (OC-071).

## Schedule (attempt 1)
D6 attempt 03 unchanged except the model: rule `windowed_policy`, budget 12,
W 96, A 8, B 0, min_gap 9, max_gap 16, theta_quantile 0.7, theta_warmup 20.

## Comparisons, iteration budget, gate
As D6: dev base `results/d5_dev_base.csv`; N = 10 single changes from
attempt 01 unless named; proxy mean T − mean S8 ≥ 0 on the 5 dev sequences;
duplicate runs; diagnostics as D6 plus the Spearman of predicted vs true g_t
on dev (exploratory, dev GT for diagnosis only). Gate G-0015: G-0014's
metric on `results/d7_val_gate.csv`, seed 20261106, bar > −1, committed with
the plan before attempt 1.

## Named risk
g_t is a difference of two noisy means over 4 frames and may be much harder
to predict than e_t; we would see a CV Spearman far below D6's and, on dev,
calls placed close to the max-gap/catch-up pattern of a weak rule.

## Scope of claim
As D6, with "a gradient-boosted predictor of the error added by deferring a
call" in place of "a box-error predictor".

## Non-goals
Changing features, model family, schedule mechanics, tracker or detector.
