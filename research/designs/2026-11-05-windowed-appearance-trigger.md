# Design Note: Appearance-consistency trigger under a 128-frame windowed call budget

Date: 2026-11-05 · Status: approved under delegation after one builder-check round (6 questions, all settled as orchestrator calls, OC-032..OC-033; owner Ruling 2026-11-05 "Owner delegates closable design calls to the orchestrator"; orchestrator calls marked "my call", decisions-log OC-029..)
Goal: research/goal-03-windowed-budget-appearance-trigger.md (direction 1 of K = 2)

## Hypothesis
On DanceTrack val, with the torchvision Faster R-CNN R50-FPN v2 detector
(COCO person), the LK tracker of `sdb/track.py` and the appearance signal
`AppSignal` of `sdb/appearance.py`, a schedule that spends a fixed number of
detector calls per 128-frame window wherever within the window the signal
asks for them, with total calls per sequence equal to stride 16's count,
gives a mean per-sequence HOTA at least 5% (relative) above the 16-phase-mean
stride 16, with a paired bootstrap 95% CI of the difference above 0, and
within 5 HOTA points of detecting every frame.

## Grounding: what was actually read or run
- Code: `sdb/trigger.py` (`BudgetedTrigger`: per-frame credit 1/16, call only
  at credit ≥ 1), `sdb/track.py` (`run_sequence` with the D3 signal hook,
  `FrameState.frames_since_call`), `sdb/appearance.py` (`AppSignal`),
  `sdb/run_schedules.py`, `scripts/d3_attempt.sh`, commit 15cfaf8.
- D3 outcome note (claim audit clear): 7 attempts under per-frame credit
  missed the dev proxy; the appearance signal correlated with box IoU to GT
  more strongly than elapsed time on all five dev sequences (exploratory dev);
  schedules that held calls back scored lower.
- Arithmetic checked today for every n < 5000: with frame 1 called and frames
  2..n split into consecutive windows of 128 frames, an allowance of 8 calls
  per full window and floor(r/16) for a last partial window of r frames gives
  exactly 1 + floor((n − 1)/16) calls, stride 16's count.
- Dev base `results/d1_dev_base.csv` (LK every + 16-phase stride 16) applies
  unchanged. Not run: any windowed schedule.

## The schedule (attempt 1) — my calls, OC-029, OC-030
`WindowedTrigger` (new class in `sdb/trigger.py`), one instance per sequence:
- Frame 1 is always a call (as every schedule). Frames 2..n are split into
  consecutive windows of W = 128 frames; a window's allowance is A = 8 calls,
  or floor(r/16) for a last window of r < 128 frames. This needs the
  sequence length n to size the last window: a schedule reading a stored
  video knows it; a live stream would cut its last window. The gate's per-
  sequence cap is checked by `gate_stats validity` as before.
- At frame t in a window with `left` calls remaining and `frames_left`
  frames remaining in the window (t included), call if `left > 0` and any of:
  (i) rule: frames since the last call + 1 ≥ min_gap, the window has not
      run more than B calls ahead of stride pace (calls used in the window
      < floor(e/16) + B, with e the frames of the window elapsed including
      t), and the fraction of reported tracks with conf < τ is ≥ φ, or there
      are no reported tracks;
  (ii) max gap: frames since the last call + 1 ≥ max_gap;
  (iii) catch-up, spaced: frames_left ≤ left × min_gap and frames since
      the last call + 1 ≥ max(1, floor(frames_left / left)), so the
      remaining allowance is spread evenly over the rest of the window and
      spent before it ends instead of being lost (builder check: the
      unspaced form would fire on consecutive frames; my call, OC-032).
- Window boundaries: windows cover frames 2..129, 130..257, …; e counts
  frames of the current window from 1; frames since the last call carries
  across windows, so min_gap and max_gap apply across a boundary, while the
  pace bound restarts (up to B calls early in a window is the intended
  borrowing). The budget is per window and per sequence; there is no local
  cap of one call per 16 frames (Goal 03 Ruling: "1 in 16 with the
  per-sequence cap of stride 16"; Goal question: budget "counted over a
  window").
- Config: new rule `windowed_app` in `parse_trigger_config` with keys
  `tau, phi, budget (16), W, A, B, min_gap, max_gap, embed_model,
  embed_device`; validated like the D3 rule (unknown keys, null τ, budget ≠
  16, A ≠ W/16 rejected). τ is the D3 statistic (computed under phase-0
  stride 16, independent of the schedule under test), so carrying it over
  is exact; later attempts may change it like any other number. Compute is
  reported with the D3 timing harness.
- Attempt-1 numbers, set without looking at any HOTA: min_gap = 8 (D3's best
  attempts used it), max_gap = 32, B = 2 (borrow at most two calls ahead of
  stride pace, so the rule cannot spend a window's allowance in its first
  half), φ = 0.25, τ = the D3 attempt-01 value
  0.811842942237854 (20th percentile of app under phase-0 stride 16 on dev,
  same tracker and signal; not recalibrated).
- `FrameState` gains `n_frames` (sequence length) so the schedule can size
  the last window; it is filled by `run_sequence` from `len(frame_files)` and
  does not change tracking.

## Fixed-stride comparison
Every frame and 16-phase stride 16 with the LK tracker; `results/d1_dev_base.csv`
on dev; on val, all three schedules in one invocation from one detector cache.

## Named risk
The signal may ask for calls in clusters where many tracks look different at
once (occlusions, fast group moves); with a per-window allowance those calls
are taken and the rest of the window runs to the max gap, so the result is a
schedule with long gaps where boxes drift unseen. We would see it as a
trigger HOTA no better than stride 16 and as a distribution of gaps with
more ≥ 24-frame gaps than stride 16 has.

## Iteration budget — my call, OC-031
- Data: the 5 dev train sequences; val is the gate data.
- N = 10 attempts, one change at a time (rule, inputs, numbers incl. W, A, B,
  min_gap, max_gap, τ, φ, or the embedding), each committed with its reason
  to the iteration log before it runs (owner Rulings on sequential single
  changes carried over by the Goal 03 Ruling).
- Proxy, selection, closing and duplicate runs as in D3: (a) mean T ≥ mean E −
  5, (b) (mean T − mean S)/mean S ≥ 0.05 with E, S from `results/d1_dev_base.csv`;
  the first attempt that meets both goes to val unchanged; 10 without:
  `Direction-closed` negative. Iteration log:
  research/designs/2026-11-05-windowed-appearance-trigger.iterations.md.

## Proposed Gates (committed with the plan, before attempt 1)
G-0010, G-0011, G-0012 with the bars of G-0007..G-0009 on
`results/d4_val_gate.csv` (25 val sequences, every | stride16 | trigger, LK
tracker, the pinned windowed config). Pinning, validity and independent
recomputation as in D3.

## Scope of claim
A pass licenses: "on DanceTrack val, with this detector, the LK tracker and an
ImageNet ResNet-18 appearance signal, a 128-frame windowed allocation of 1 in
16 detector calls gives higher HOTA than a fixed stride of equal per-sequence
call count, at a measured extra cost of X ms per frame for the embedding". It
does not license claims for live streams without known length (the last
window uses n), other budgets, window lengths not tried, detectors, trackers
or benchmarks, or compute savings in general.

## Non-goals
- Changing the tracker, detector or embedding training.
- Budgets other than 1/16 per sequence.
