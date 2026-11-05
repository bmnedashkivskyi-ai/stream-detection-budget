# Design Note: Budgeted trigger on Kalman uncertainty and appearance consistency, 1 in 16 calls

Date: 2026-11-05 · Status: approved under delegation, after one builder-check round (owner Ruling 2026-11-05 "Owner delegates closable design calls to the orchestrator"; every orchestrator call is marked "my call" and listed in research/decisions-log.md)
Goal: research/goal-02-kalman-appearance-trigger.md

## Hypothesis
On DanceTrack val, with the torchvision Faster R-CNN R50-FPN v2 detector
(COCO person) and a SORT-style Kalman tracker (IoU association, no
appearance in association), a detector schedule triggered by each
track's appearance consistency (cosine similarity of an ImageNet
ResNet-18 embedding of its predicted box to the embedding at its last
matched detection) weighted by its Kalman position uncertainty, held to
at most the call count of a fixed stride 16, gives a mean per-sequence
HOTA at least 5% (relative) above the 16-phase-mean stride 16 of the same
tracker, with a paired bootstrap 95% CI of the difference above 0, and
within 5 HOTA points of detecting every frame.

## Grounding: what was actually read or run
- Code: `sdb/track.py` (LK tracker, `FrameState`, `run_sequence`,
  IoU + Hungarian `match`, `MAX_MISSES`, report rule `misses == 0`),
  `sdb/trigger.py` (`BudgetedTrigger`: credit 1/16 per frame, call only
  at credit ≥ 1, rule or full credit `C_max`, `min_gap`), commit 1aa7a34.
- D1 outcome (claim audit clear):
  research/designs/2026-11-05-budgeted-confidence-trigger.outcome.md.
  With LK point survival, three attempts missed the dev proxy
  (relative to stride 16: an exploratory −0.058, an exploratory −0.049
  and an exploratory −0.008, dev);
  the trigger's calls came in bursts; point-survival confidence
  correlated with box IoU to GT no better than frames since the last
  call (research/diagnostics/d1_signal_candidates_dev.txt).
- Dev data: dancetrack0006, 0008, 0012, 0032, 0051 (train1, 5,095
  frames, 1920×1080, 20 fps); GT has a mean of 5.6–10.8 people per frame,
  max 12 (counted from gt.txt today). Detector cache
  `runs/dets/train1/*.npz` exists; detector median 47–49 ms per frame on
  the RTX 4070 Ti.
- Environment: torch 2.5.1+cu124, torchvision 0.20.1. ResNet-18 ImageNet
  weights are not yet in the torch cache (to be downloaded and recorded
  in data_manifest/README.md with sha256).
- Not run: nothing of the Kalman tracker or of this trigger exists yet.
  The LK baselines do not carry over (Goal 02 Ruling).

## The tracker (shared by every schedule) — my calls, decisions-log OC-002..OC-005, OC-013
- Own code `sdb/kalman.py`, numpy/scipy only. State (cx, cy, a, h,
  vcx, vcy, va, vh), constant velocity, noise scaled by box height as in
  the ByteTrack/DeepSORT `KalmanFilterXYAH` (position std h/20, velocity
  std h/160). Written from the published equations, not copied.
- Every frame: predict all tracks. Between detector calls the reported
  box is the predicted mean.
- At a detector call: IoU + Hungarian on predicted boxes vs detections
  with score ≥ 0.5, IoU ≥ 0.3 (as in D1); matched tracks are updated;
  an unmatched detection starts a track; a track unmatched at
  `MAX_MISSES = 2` consecutive calls is removed; only tracks with
  `misses == 0` are reported (as in D1).
- Kalman noise and initial covariance follow ByteTrack's
  `KalmanFilterXYAH` (measurement std h/20 for position and height,
  1e-1 for aspect; initial std 2·h/20, 10·h/160; exact values in the plan). At a call frame a
  matched track reports the posterior mean. (OC-013)
- No tuning of the filter. If on dev the Kalman every-frame or 16-phase
  stride 16 mean HOTA is more than 2.0 points below the LK tracker's
  (an exploratory 30.84 and an exploratory 24.36 on dev, means of
  per-sequence HOTA in results/d1_dev_base.csv), the direction stops before attempt 1 and
  goes to the owner. 2.0 is about the spread of a 5-sequence mean given
  the exploratory ±4-point per-sequence spread seen on dev in Goal 01. (OC-013)
- Appearance plays no part in association, so the tracker's boxes and
  IDs are a function of the call frames only. Baselines (every frame,
  strides) never compute an embedding, and a change of the embedding is
  a change of the schedule's input, not of the tracker. (OC-004)

## The confidence signal — my calls, OC-006..OC-008, OC-015
- Embedding: torchvision ResNet-18, ImageNet-1K V1 weights, output of
  the global average pool (512-d), L2-normalised; input is the box crop
  from the full-resolution RGB frame, clipped to the image, resized to
  256×128 (h×w), ImageNet normalisation; batched per frame on the GPU in
  eval mode with `torch.backends.cudnn.deterministic = True` and
  `benchmark = False`, so duplicate runs can match byte for byte. (OC-006)
- Reference embedding of a track: embedding of its detection box at its
  last matched call (set at birth and at each match).
- Per frame, for each reported track: `app = cos(e_pred, e_ref)` and
  `unc = sqrt(P_cx + P_cy) / h` from the predicted covariance; the
  confidence is `conf = app · exp(−unc)`. Both factors are in (0, 1] in
  practice; no free weight. (OC-007)
- Intended property: with height-scaled noise, `unc` follows only a
  track's update history, so it is the same for all tracks matched at
  the last call and differs only for tracks born recently or rematched
  after a miss. It acts as a threshold on `app` that tightens with time
  since the call; telling tracks apart is the job of `app`. The Goal
  Ruling asks for both parts; this note does not claim the covariance
  separates tracks. The diagnosis after a failed attempt reports the
  Spearman correlation with IoU to GT for `app`, `conf` and frames since
  the call. (OC-015)
- Compute is measured and reported (owner Ruling "Goal 02 appearance
  feature … compute reported"): per frame, wall time of crop + embedding
  (GPU, synchronised) and of the Kalman step (CPU), mean and median per
  sequence, next to the detector's 47–49 ms per call; every result table
  states the embedding ms per frame and the ratio to the detector. (OC-008)

## The schedule (attempt 1) — my calls, OC-009
- `BudgetedTrigger` from D1 unchanged: credit, frame 1 always called,
  call if credit ≥ 1 and either (i) the fraction of reported tracks with
  `conf < τ` is ≥ φ, or no reported tracks, or (ii) credit ≥ `C_max`.
  Calls ≤ 1 + floor((n − 1)/16) by construction.
- Attempt-1 numbers, set without looking at any HOTA: `C_max = 4`,
  `φ = 0.25`, `min_gap = 0` (D1 attempt 1's), and `τ` = 20th percentile
  of all per-track, per-frame `conf` (frames ≥ 2) on the 5 dev sequences
  under phase-0 stride 16 tracking, a label-free statistic, computed
  once, written to the iteration log, then fixed. `FrameState` gains
  `track_confs` from this signal; the LK fields are dropped from the new
  tracker's state.

## Fixed-stride comparison
Every frame (single run) and stride 16 at all 16 phases, per-sequence
HOTA of stride 16 = the mean over phases (owner Ruling, carried over),
all with the Kalman tracker, from the same detector cache.

## Baseline curve before attempt 1 — my call, OC-010
On the 5 dev sequences, Kalman tracker: every frame, stride 2, 4, 8 and
16 (16-phase mean) and 32 (phase 0), as D1's baseline curve. If on dev
mean HOTA(every) < 1.05 · mean HOTA(stride 16), bar (b) could be met
only by a trigger above every-frame detection; then the direction stops
before attempt 1 and the curve goes to the owner (the Goal Ruling says
the 1/16 operating point was chosen on the LK curve). Otherwise
attempt 1 runs. No trigger is run before this check.

## Named risk
DanceTrack dancers wear look-alike costumes, so an ImageNet embedding
may give high similarity when a predicted box has slid onto a
neighbouring dancer; and the covariance factor grows almost the same way
for every track (a function of frames since the track's last update), so
it may add only elapsed time, i.e. the stride. Then the trigger ends up
no better than stride 16. We would see it on dev as (a) a Spearman
correlation of `app` with the track's IoU to its best GT box under
phase-0 stride 16 no larger in magnitude than that of frames since the
last call (the D1 diagnosis, rerun for the new signal before attempt 2
if attempt 1 fails), and (b) a trigger HOTA within noise of stride 16.

## Iteration budget — my calls, OC-011
- Data: the 5 dev sequences (train1), disjoint from val, the gate data.
- N = 10 attempts, one at a time (as D1). Each attempt is one change to
  the schedule (its rule, its inputs, its numbers, or the embedding model
  that feeds `app`, since the embedding does not move any box), written
  with its reason to the iteration log before it runs. The tracker, the
  detector, the association, the credit construction and the 1/16 budget
  are not varied.
- Proxy on dev (means over 5 sequences of per-sequence HOTA): (a)
  trigger ≥ every − 5 and (b) trigger − stride16 ≥ 0.05 · stride16
  (stride 16 = 16-phase mean, run once before attempt 1).
- Selection: the first attempt that meets the proxy goes to the gate
  unchanged; no later attempts run (practice 6 skip condition kept).
- 10 attempts without the proxy: `Direction-closed`, negative, val not
  run. Extending N is the owner's Ruling.
- Every run is computed twice and accepted only when both copies are
  byte-identical (tracker files and CSV), ≤ 4 workers (owner Ruling).
- Determinism check before τ is computed: the embedding of the same
  crops twice in separate processes and a duplicate smoke trigger run on
  one dev sequence must be byte-identical, with
  `torch.use_deterministic_algorithms(True)` and
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`. If not, the embedding moves to the
  CPU with a fixed thread count (no rounding of `conf`, no change to the
  owner's byte-identity rule); per-frame cost is then reported both as
  measured on the CPU and from a separate GPU timing pass. Timings never
  go into byte-checked files. (OC-014)
- Iteration log: research/designs/2026-11-05-kalman-appearance-trigger.iterations.md.

## Proposed Gates (committed with the plan, before attempt 1)
Numbered after the D1 gates: G-0004, G-0005, G-0006. Same three bars as
G-0001..G-0003 (Goal 02 Ruling "carries over everything else"), on the
raw file `results/d2_val_gate.csv` (schedule every | stride16 | trigger,
phase, seq, calls, frames, HOTA), 25 DanceTrack val sequences, with the
Kalman tracker:
- **G-0004** relative gain: (mean T − mean S) / mean S ≥ 0.05.
- **G-0005** accuracy: mean T − mean E ≥ −5.0 HOTA points.
- **G-0006** paired bootstrap: 2.5th percentile of 10,000 resampled
  means of (T − S), `numpy.random.default_rng(20261105)`, > 0.
- Validity (not a gate, blocks the run): `gate_stats validity` with
  calls ≤ 1 + floor((n − 1)/16) on every sequence, one config sha, 25
  sequences.
- When an attempt meets the proxy, its commit and the sha256 of its
  parameter file are pinned in a Ledger `Ruling` naming G-0004 before val
  is downloaded; only that attempt runs on val.
- Recomputation (practice 8): an independent reader recomputes the three
  values from the raw files before the verdicts are recorded.

## Scope of claim
A pass licenses: "on DanceTrack val, with this detector and this Kalman
tracker, at 1 in 16 detector calls, this appearance-and-uncertainty
trigger gives higher HOTA than a fixed stride of equal call count, at a
measured extra cost of X ms per frame for the embedding". It does not
license claims about compute or energy savings in general (the
embedding runs every frame and is reported, not budgeted), about other
detectors, trackers, budgets or benchmarks, or that appearance-based
triggering works in general. A fail closes this rule at this budget only.

## Non-goals
- Appearance in association (Re-ID matching, DeepSORT cascade), which
  would change the tracker and the baselines.
- Fine-tuning the detector or the embedding.
- Budgets other than 1/16; latency or energy measurement beyond the
  per-frame embedding timing.
