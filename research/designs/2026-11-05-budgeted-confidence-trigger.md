# Design Note: Budgeted confidence trigger at 1 in 16 detector calls

Date: 2026-11-05 · Status: approved (owner, 2026-11-05)
Goal: research/goal-01-confidence-triggered-detection.md

## Hypothesis
On DanceTrack val, with the torchvision Faster R-CNN R50-FPN v2 detector
(COCO person) and the LK-flow tracker of `sdb/track.py`, a detector
schedule triggered by the tracker's own point-survival confidence, held
to at most the call count of a fixed stride 16, gives a mean
per-sequence HOTA at least 5% (relative) above stride 16, with a paired
bootstrap 95% CI of the difference above 0, and within 5 HOTA points of
detecting every frame.

## Grounding: what was actually read or run
- Code: `sdb/detect.py` (detector cache, person label 1 from
  `FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1.meta`), `sdb/track.py`
  (LK median-flow propagation, forward-backward check, IoU + Hungarian
  association, `FrameState` passed to the schedule), `sdb/evaluate.py`
  (TrackEval 12c8791, MotChallenge2DBox, DanceTrack's own call pattern),
  commit 10aa45b.
- Baseline-only measurement on 5 train dev sequences (dancetrack0006,
  0008, 0012, 0032, 0051; 5,095 frames), no trigger run:
  `results/baseline_curve_train_dev*.csv` @ 97f9d14. Combined HOTA:
  every frame 30.2, stride 2 30.2, 4 28.2, 8 26.2, 16 22.9, 32 21.5.
  From every frame to stride 16, DetA falls 62.1 → 49.4 and AssA
  14.9 → 10.7. Per-sequence HOTA differences between schedules spread
  about ±4 points.
- Detector cost: median 47–49 ms per frame on the RTX 4070 Ti (cached
  `ms_per_frame`). The tracker runs on CPU at about 80–100 frames/s.
- Data: DanceTrack train1 (sha256 in data_manifest/README.md). Val is
  not downloaded.
- Background (Goal Note prior evidence): no source in the staging series
  couples compute to tracker confidence during continuous tracking;
  HopTrack (Li et al., 2024) samples detection frames by content, read
  only through the staging draft's summary.

## The schedule (direction 1, attempt 1)
- Frame 1 is always a detector call, for every schedule.
- Credit: `c = 0` after the frame-1 call; each later frame adds 1/16
  *before* the decision on that frame; a call costs 1. A call is
  allowed only if `c ≥ 1`. So calls ≤ 1 + floor((n − 1)/16), which is
  exactly stride 16's count on an n-frame sequence. Matched cost is a
  property of the construction; the gate also counts it.
- Call on frame t if `c ≥ 1` and either:
  (i) trigger: the fraction of current tracks with confidence `< τ`
  is `≥ φ`, or there are no tracks; or
  (ii) full credit: `c ≥ C_max`.
- Confidence of a track is `flow_box`'s fraction of grid points that
  pass the status and forward-backward checks on the last flow step;
  it is reset to 1 at a matched detection.
- Tracks the rule looks at (for the trigger and for τ): the reported
  tracks, i.e. `misses == 0`, read after the flow step and before any
  detector call on that frame. New tracks start at confidence 1.0 and
  count. No reported tracks: the trigger fires (if credit allows).
  (Builder-check answer; my call.)
- Attempt-1 numbers, set without looking at any HOTA:
  `C_max = 4`; `φ = 0.25`; `τ` = 20th percentile of all per-track,
  per-frame confidences (tracks as defined above, every frame from
  frame 2) on the 5 dev sequences, logged under phase-0 stride 16
  tracking (a label-free statistic). The trigger tests `conf < τ`.
  Confidence moves in steps of 1/64; if the percentile is 1.0, then
  `τ = 1.0` (any lost point counts), decided here in advance and not an
  attempt. `τ` is computed once, written to the iteration log, then
  fixed. (Fallback: my call.)
- Everything else (detector score 0.5, IoU 0.3, max misses 2, grid 8,
  FB 1 px, flow at half resolution) is unchanged from the baseline.
- Implementation: `FrameState` is widened before attempt 1 so a schedule
  can read what the tracker already holds (track boxes, misses, per-point
  forward-backward errors, image size). The tracker's boxes and IDs stay
  a function of the call frames only, so the baselines need no re-run;
  a test checks that stride output is byte-identical before and after
  the change.

## Fixed-stride comparison
Stride 16 is evaluated at all 16 phases: phase p calls frame 1 and every
frame t with (t − 1 − p) mod 16 = 0. Its per-sequence HOTA is the mean
over the 16 phases (owner, 2026-11-05). Detections are cached, so this
costs CPU time only. Every frame is a single run.

## Named risk
Point survival may not see the failures that cost HOTA at stride 16. A
box can slide onto a neighbouring dancer who looks alike while its
points keep surviving, and a dancer entering the frame has no track to
lose confidence. Both lose DetA and AssA with no trigger firing. We
would see it on dev as a trigger HOTA no better than stride 16,
together with call times that do not line up with the frames where
stride 16's matched-detection IoU drops. The iteration log records that
check for each failed attempt.

## Iteration budget
- Data: the 5 dev sequences above (train1), disjoint from val, which is
  the gate data.
- N = 10 attempts, run one at a time (owner, 2026-11-05). Each attempt
  is a single change to the schedule (its rule, its inputs or its
  numbers), chosen
  in response to a failure seen in the previous attempt. The change and
  its reason are written to the iteration log before the attempt runs.
  An attempt may change only which frames get a detector call: it may
  read any state the tracker already holds (boxes, overlaps, distance to
  the frame border, forward-backward error sizes), but the tracker's
  boxes and IDs given the call frames, the detector, the association,
  the credit construction and the 1/16 budget are not varied. (Boundary:
  my call, from the owner's "one change to the schedule".)
- Proxy criterion on dev (means over the 5 sequences of per-sequence
  HOTA): (a) trigger ≥ every frame − 5, and (b) trigger − stride 16 ≥
  0.05 × stride 16, with stride 16 the 16-phase mean per sequence. The
  phase-mean stride 16 on dev is run once, before attempt 1.
- Selection rule: the first attempt that meets the proxy goes to the
  gate unchanged; later attempts are not run. There is no choice among
  several passing attempts, which keeps practice 6's skip condition
  (one configuration reaches the gate). The number of attempts used is
  reported with any result.
- If 10 attempts pass without meeting the proxy: `Direction-closed`,
  negative, val not run. Extending N is the owner's Ruling, before the
  extra runs.
- Iteration log: `research/designs/2026-11-05-budgeted-confidence-trigger.iterations.md`.

## Proposed Gates
- **G-0001, val gate (decides the direction).** On all 25 DanceTrack val
  sequences, run every frame, stride 16 at all 16 phases (per-sequence
  HOTA = mean over phases) and the selected trigger attempt, all from
  one detector cache. Per-sequence HOTA via
  `sdb/evaluate.py`. Pass needs all of:
  (a) mean HOTA(trigger) ≥ mean HOTA(every frame) − 5.0;
  (b) mean HOTA(trigger) − mean HOTA(stride 16) ≥ 0.05 × mean HOTA(stride 16);
  (c) the 95% paired bootstrap CI (10,000 resamples of the 25
      sequences, seed 20261105, percentile method) of the per-sequence
      difference trigger − stride 16 has lower bound > 0;
  (d) on every sequence, trigger calls ≤ 1 + floor((n − 1)/16), the
      phase-0 stride 16 count, which no phase undercuts (a validity
      check: if it fails, the run is invalid, not a negative result).
  Derivation: Ledger Rulings of 2026-11-05 ("Accuracy margin…", "Call
  budget 1/16…", "Stride 16 as a 16-phase mean"). The gate file with
  these thresholds is committed with the plan, before attempt 1. When an
  attempt meets the proxy, its identity (commit plus sha256 of its
  parameter file) is recorded in a Ledger `Ruling` naming G-0001 before
  val is downloaded; only that pinned attempt is run on val.
  (Order: my call.)
- Recomputation (practice 8): a separate reader recomputes (a)–(d) from
  the raw tracker files and TrackEval output, independent of the gate
  script, before the verdict is recorded.

## Scope of claim
A pass licenses: "on DanceTrack val, with this detector and this
appearance-free LK tracker, at 1 in 16 detector calls, this budgeted
confidence trigger gives higher HOTA than a fixed stride of equal call
count." It does not license claims about other detectors, trackers,
budgets, benchmarks or wall-clock or energy savings, since only detector
calls are counted. It also does not license claims that confidence
triggering "works" in general: absolute HOTA here is about 30, far below
DanceTrack-tuned systems. A fail closes this rule at this budget only.

## Non-goals
- Improving the baseline tracker or the association (Re-ID, Kalman,
  ByteTrack-style two-stage matching).
- Fine-tuning the detector.
- Energy or latency measurement.
- Other budgets than 1/16.
