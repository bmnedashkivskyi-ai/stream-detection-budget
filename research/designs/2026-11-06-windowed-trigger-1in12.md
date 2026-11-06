# Design Note: Windowed appearance trigger at 1 in 12 calls against fixed stride 8

Date: 2026-11-06 · Status: approved under delegation after one builder-check round (3 questions, all settled as orchestrator calls, OC-044..OC-046; owner Ruling 2026-11-05 "Owner delegates closable design calls to the orchestrator"; orchestrator calls marked "my call", decisions-log OC-040..OC-046)
Goal: research/goal-04-call-savings-at-stride8-quality.md (direction 1 of K = 2, "D5")

## Hypothesis
On DanceTrack val, with the torchvision Faster R-CNN R50-FPN v2 detector
(COCO person), the LK tracker of `sdb/track.py` and the appearance signal
`AppSignal` of `sdb/appearance.py`, the windowed schedule `WindowedTrigger`
run at 1 in 12 (a 96-frame window with 8 calls, at most 1 + floor((n − 1)/12)
calls per sequence, a third fewer than stride 8) gives per-sequence HOTA whose
paired difference to the 8-phase-mean stride 8 has a 95% bootstrap CI lower
bound above −1 HOTA point.

## Grounding: what was actually read or run
- Goal 04 note and Ledger Ruling 2026-11-06 "Goal 04 operating point, bar
  and budget".
- Code: `sdb/trigger.py` (`WindowedTrigger`, `_parse_windowed`: budget fixed
  at 16, W a multiple of 16 with A = W/16), `sdb/run_schedules.py`
  (`BUDGET = 16`, schedules every | stride16 | trigger, 16 phases for
  stride16), `sdb/gate_stats.py` (16 stride16 phases, validity cap
  1 + (frames − 1)//16, seed 20261105), commit 5b6fab2.
- D4 outcome note (claim audit clear): at 1 in 16 the windowed trigger's
  best of 6 attempts was an exploratory +0.0467 relative to the 16-phase
  stride 16 on dev, i.e. it recovered part of the HOTA a fixed stride loses
  at that call rate; its exploratory diagnosis had 60 gaps of 24 frames or
  more over the five sequences in attempt 01.
- Fixed-stride curve, phase 0, earlier code (results/baseline_curve_train_dev*.csv,
  COMBINED_SEQ): stride 8 an exploratory 26.21, stride 16 an exploratory
  22.88. Not run: 8-phase stride 8 or stride 12 with the current code; the
  dev base below is the plan's first run.
- Arithmetic (same as D4, budget 12): with frame 1 called and frames 2..n in
  windows of W = 12·A frames, A calls per full window and floor(r/12) for a
  last window of r frames, the total is exactly 1 + floor((n − 1)/12);
  checked 2026-11-06 for every n < 5000 with W = 96.

## The schedule (attempt 1) — my calls, OC-040, OC-041
- `WindowedTrigger` unchanged in its rules (i) rule with min_gap and pace
  bound B, (ii) max gap, (iii) spaced catch-up; `budget` becomes a parameter
  (12 here) for the allowance of a last window and the pace bound
  e // budget + B. Config rule `windowed_app` accepts budget 12 or 16, with
  W a multiple of budget and A = W / budget. D1–D4 configs parse unchanged.
- Attempt-1 numbers, set without any HOTA at 1 in 12: W = 96, A = 8, B = 2,
  min_gap = 6, max_gap = 16, τ = 0.811842942237854 (the D3/D4 value, 20th
  percentile of app under phase-0 stride 16 on dev; not recalibrated),
  φ = 0.25, embedding ImageNet ResNet-18 on CUDA. Reasons: W keeps 8 calls
  per window as in D4; min_gap at half the stride pace as in D4 (8 of 16);
  max_gap 16 = twice stride 8's spacing, because long gaps were D4's named
  failure and stride 8 never waits more than 8 frames.

## Comparisons and dev base — my call, OC-042
`sdb/run_schedules.py` gains schedules `stride8` (8 phases) and `stride12`
(12 phases) next to `stride16`; the trigger's cap comes from its config's
budget (12 or 16) (final review: corrected from a `--budget` option).
Dev base `results/d5_dev_base.csv`: every, stride8 (8 phases), stride12
(12 phases), LK tracker, 5 dev train sequences, duplicate runs. stride12
is context only (the trigger against a fixed stride of equal call count),
not a bar. On val: every, stride8, stride12 and trigger in one invocation
from one detector cache; only stride8 and trigger enter the gate.

## Named risk
At a third fewer calls the fixed-stride loss between stride 8 and stride 12 may
be larger than what the signal recovers; D4's recovery at 1 in 16 was
about 1 HOTA point (exploratory). We would see it on dev as trigger below
stride 8 by more than the proxy allows, with trigger closer to stride 12
than to stride 8.

## Iteration budget — my call, OC-043
- Data: the 5 dev train sequences (dancetrack0006, 0008, 0012, 0032, 0051);
  val is the gate data and stays unread until an attempt meets the proxy.
- N = 10 attempts, one change at a time (rule numbers W, A, B, min_gap,
  max_gap, τ, φ, or the embedding), each committed with its reason to
  research/designs/2026-11-06-windowed-trigger-1in12.iterations.md before it
  runs; duplicate runs with ≤ 4 workers, accepted only when CSV and tracker
  files are byte-identical; cap checked by `gate_stats validity --budget 12`.
- Proxy: mean T − mean S8 ≥ 0 over the 5 dev sequences (T trigger HOTA, S8
  the 8-phase mean of stride 8), from `results/d5_dev_base.csv`. Stricter
  than the val bar (−1) because 5 sequences are noisy and the val bar is a
  CI lower bound, not a mean. The first attempt that meets it goes to val
  unchanged; 10 without: `Direction-closed` negative.
- Each attempt changes one thing from attempt 01, unless its logged reason
  names a later attempt as its base (builder check; my call, OC-045).

## Statistics code — my call, OC-046 (builder check)
`sdb/gate_stats.py` keeps its G-0001..G-0003 and `proxy` modes unchanged
and gains (final review: the D5 modes accept stride8 and stride12 only,
reject stride16): a loader that keeps rows of a `strideK` schedule by K (phases
0..K−1); mode `G-0013` (the gate text below); mode `proxy-s8` printing
mean T − mean S8 in HOTA points last; `validity --budget {12,16}` (default
16) for the cap. stride12 rows never enter S8.

## Val data and cost — my call, OC-044 (builder check)
The plan's val task downloads `val.zip` (sha256 `90ba30973761ce0b81a9654c11086d87537392475ac8bc666d842e645641277c`,
as in the D4 plan), records its location and checksum in a tracked file,
and builds the detection cache twice within tolerance, only after an
attempt meets the proxy. GPU use so far across Goals 01–03 is well under
1 hour (process log); the val run is detection once (GPU) plus CPU
tracking of 22 schedule rows × 25 sequences, run twice; stride12 stays
on val as context.

## Proposed Gates (committed with the plan, before attempt 1)
G-0013: on `results/d5_val_gate.csv` (25 val sequences; every, stride8 with
phases 0..7, stride12 with phases 0..11, trigger; LK tracker; the pinned
config): per sequence S8 = mean HOTA of the 8 stride8 rows, T = trigger
HOTA; d = T − S8 ordered by seq name; 10,000 paired bootstrap resamples
with `numpy.random.default_rng(20261106)`; value = 2.5th percentile of the
resampled means; pass if > −1. Value −1000000000.0 if the file lacks exactly
25 sequences with 8 stride8 rows and 1 trigger row each, or if any trigger
row has calls > 1 + (frames − 1)//12. Independent blind recompute as before.

## Scope of claim
A pass licenses: "on DanceTrack val, with this detector, the LK tracker and
an ImageNet ResNet-18 appearance signal, a 96-frame windowed allocation of
1 in 12 detector calls is not worse than a fixed stride of 8 by more than
1 HOTA point (95% CI lower bound), at a measured extra cost of X ms per frame
for the signal". It does not license: equivalence or superiority, other
budgets, live streams without known length (the last window uses n), other
detectors, trackers or benchmarks, or net compute savings without the signal
cost (reported separately).

## Non-goals
- Changing the tracker, detector or embedding training.
- Budgets other than 1 in 12 for the trigger.
