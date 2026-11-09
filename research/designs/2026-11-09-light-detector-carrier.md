# Design Note: light-detector re-anchoring as the box carrier at fixed stride 12

Date: 2026-11-09 · Status: approved under delegation after one builder-check round (6 questions, all settled as orchestrator calls OC-084..OC-088; owner Ruling 2026-11-05 "Owner delegates closable design calls to the orchestrator"; choice of direction: OC-083 and owner Ruling 2026-11-09 "Goal 06: a cheap detector that only moves existing tracks counts as a carrier")
Goal: research/goal-06-stronger-carrier.md (direction 2 of K = 2, "D9")

## Designed around the negative of D8
D8 (RAFT-small dense flow, closed negative on the dev proxy) and LK both move
a box by the motion of points inside it. The D8 diagnosis and the selection
analysis (research/designs/2026-11-09-goal06-direction2-selection.md) found
that such carriers do not follow the person's box size or shape. In the
oracle bound, following size and shape is worth an exploratory 9 HOTA on top
of following translation. D9 therefore takes box geometry from a detector
instead of from point motion.

## Hypothesis
On DanceTrack val, with the expensive detector (torchvision Faster R-CNN
R50-FPN v2) on a fixed stride of 12, a carrier works as follows: on every
frame between calls, each track's LK-moved box is replaced by the matched
person box of a light detector (torchvision Faster R-CNN MobileNetV3-Large-FPN,
COCO). Everything else of the LK tracker is unchanged, and births come only
from the expensive detector. This carrier gives per-sequence HOTA (12-phase
mean) whose paired difference to the LK tracker at a fixed stride of 8
(8-phase mean) has a 95% bootstrap CI lower bound above −1.

## Grounding: what was actually read or run
- Goal 06 note; Ledger Rulings 2026-11-07 "Goal 06: stronger carrier …",
  "Goal 06 reuses DanceTrack val", 2026-11-09 "Goal 06: a cheap detector
  that only moves existing tracks counts as a carrier".
- Selection analysis (run on dev, exploratory, oracle reads dev GT):
  research/designs/2026-11-09-goal06-direction2-selection.md,
  results/goal06_ceiling_dev.csv, results/goal06_every_dev.csv,
  research/diagnostics/goal06_ceiling_summary_dev.txt. LK at stride 12: CI
  lower an exploratory −1.86 against LK stride 8. Oracle translation: an
  exploratory +2.56. Oracle translation and size: an exploratory +10.43. LK
  with the expensive detector on every frame: an exploratory +2.95.
- Code: `sdb/track.py` `run_sequence` (LK step per frame for every track;
  at a call, Hungarian IoU ≥ 0.3 matching, unmatched detections start
  tracks, MAX_MISSES 2; reported tracks have misses == 0; DET_SCORE 0.5);
  `sdb/detect.py` (R50 v2, person class, MIN_SCORE 0.05 cached, ms per frame
  stored); `sdb/compare_dets.py` (box tolerance 0.01 px, score 1e-4);
  `sdb/run_schedules.py` (`--tracker lk|kalman|raft`, carrier meta);
  `sdb/gate_stats.py` (`proxy-d8`, `G-0016`).
- torchvision 0.20.1 weight metadata: MobileNetV3-Large-FPN Faster R-CNN 32.8
  COCO box mAP and 4.49 GFLOPs, against R50-FPN v2 46.7 mAP and 280 GFLOPs.
  The weights are not downloaded yet.
- Detections of the expensive detector exist for train1 (20 sequences) and
  val (25): runs/dets/train1, runs/dets/val.
- Not run: the light detector on any frame.

## The carrier — my calls (OC-083..OC-088)
- Light detection cache: `sdb/detect.py --model mobilenet_v3_large_fpn`
  (default model unchanged, so R50 output stays byte-identical). COCO_V1
  weights, person class, MIN_SCORE 0.05, the weights' own transforms (its
  default min_size 800), same output format and per-frame ms, written to
  `runs/dets_light/<split>/`. Computed twice and compared with
  `sdb/compare_dets.py` (same tolerances). Like the expensive detector's
  cache, it is computed on every frame once, and the tracker reads it only
  on non-call frames.
- Carrier step at a frame t ≥ 2 that is not a call frame:
  1. the LK step as now, for every track;
  2. light boxes of frame t with score ≥ `light_score` are matched to all
     tracks (LK-moved boxes) by Hungarian IoU, keeping pairs with IoU ≥
     `snap_iou`;
  3. a matched track's box becomes the light box (`snap` = "replace").
     Unmatched tracks keep their LK box. Light boxes never start, end or
     revive tracks, and misses are not changed.
  At call frames the light detector is not used: the step is LK followed by
  the existing call logic, exactly as now.
- Carrier config JSON (`configs/d9_attemptNN.json`): `carrier` "light",
  `light_score` (0..1), `snap_iou` (0..1), `snap` ("replace" or "blend": in
  "blend" the box is the mean of the LK box and the light box), and the
  light cache's model name. Unknown keys are rejected; its sha256 goes into
  the run meta. Attempt 01: light_score 0.5, snap_iou 0.5, replace.
- `run_sequence(..., carrier="light", light_dets=..., carrier_cfg=...)`.
  With carrier "lk", the output stays byte-identical (golden test).
  Runner: `--tracker light --light-dets DIR --carrier-config JSON`.

## Named risk
The light detector (32.8 against 46.7 mAP) misses dancers or merges two
crossing dancers into one box, and in crowds a track snaps onto a neighbour.
Snapping then copies identity errors into every frame between calls. We
would see DetA above LK stride 12 but AssA at or below it, with IDSW higher
than LK stride 12 (an exploratory 158.9). The every-frame LK run with the
expensive detector already shows this pattern (IDSW an exploratory 287.5).

## Iteration budget
- Dev: all 20 DanceTrack train1 sequences, the same as D8. Base:
  results/d8_dev_base.csv (LK stride 8 and stride 12, A == B). Disjoint from
  the gate data (val).
- N = 10 attempts, one change at a time from attempt 01 unless the logged
  reason names another base. What is varied: light_score, snap_iou, snap
  ("replace" / "blend"). The light model can change at most once (to the
  320 variant or SSDlite), only if the log names the detector's misses or
  its cost as the limit.
- Each attempt: carrier "light" at stride 12 (12 phases) on the 20 dev
  sequences, run twice (A == B), ≤ 4 workers.
- Proxy, the same form as the gate, on dev: lower bound of the 95% paired
  bootstrap CI (seed 20261107, 10,000 resamples) of the per-sequence
  difference, light stride-12 mean minus LK stride-8 mean, must be > −1
  (`gate_stats proxy-d8`, which works for any attempt file). The first
  attempt meeting it is pinned by a Ledger Ruling naming G-0017 and goes to
  val unchanged. If N runs out without a pass: `Direction-closed` negative.
- Per attempt (diagnosis, exploratory, dev GT): DetA, AssA and IDSW against
  LK stride 12; the share of tracks snapped per frame; and the carrier-only
  IoU at 12 frames from `scripts/d8_carrier_diag.py`, extended to the
  light carrier.
- Compute: the light detector's ms per frame from its cache run, reported
  next to the expensive detector's ms per call.
- GPU: the light cache for train1 and val, twice each (about 47,000 frames
  per pass), is well within the remaining Goal 06 budget.

## Proposed Gate (committed with the plan, before attempt 1)
G-0017: raw files results/d9_val_gate.csv (light carrier, pinned config,
stride12 phases 0..11 only) and results/d7_val_gate.csv (LK stride8 phases
0..7, committed in Goal 05). Per val sequence: T = mean HOTA of the 12
stride12 rows of file (1); S8 = mean HOTA of the 8 stride8 rows of file (2).
d = T − S8, ordered by sequence name. 10,000 paired bootstrap resamples with
`numpy.random.default_rng(20261107)`; value = 2.5th percentile of the
resampled means; pass if > −1. The value is −1000000000.0 unless file (1)
has exactly 25 sequences with exactly 12 stride12 rows (phases 0..11) each
and file (2) has the same 25 sequences with exactly 8 stride8 rows each.
Other rows do not enter the value. This is the same statistic as G-0016.

## Scope of claim
A pass licenses this statement: "on DanceTrack val (used a second time), with
this expensive detector at a fixed stride of 12 and a light detector
(MobileNetV3-Large-FPN Faster R-CNN) on every frame that only moves existing
tracks, HOTA is not worse than the LK tracker with the expensive detector at
a fixed stride of 8 by more than 1 point (95% CI lower bound), at a measured
light-detector cost of X ms per frame". It does not license net compute
savings (reported, not gated), other light detectors, other benchmarks,
strides or adaptive schedules, or "a tracker without a detector".

## Non-goals
- Changing the expensive detector, association at calls, track birth or
  removal.
- Training or fine-tuning any detector.
- Using the light detector to start tracks (that would be a different
  schedule question).

## Builder check (one round) — settled as my calls
- Phases and the light cache (answered by the design): the light cache is
  computed once per frame and shared by all 12 phases; only the call frames
  move with the phase. Frame 1 is always a call (`run_sequence`: `t == 1 or
  schedule(st)`), so tracks exist from frame 1 in every phase. The light step
  runs only at frames t ≥ 2 that are not calls.
- Light cache reproducibility (OC-084): `sdb/detect.py` as for the R50 cache
  (batch 1, CUDA, no extra determinism flags; the R50 cache passed the same
  tolerances). If A and B differ beyond compare_dets' tolerances, rerun with
  `torch.use_deterministic_algorithms(True)` and cudnn deterministic; if they
  still differ, stop and go to the owner. Tolerances are never loosened.
- Proxy and base (answered by the code): `gate_stats proxy-d8 BASE ATTEMPT`
  compares the base file's stride8 rows with the attempt file's stride12
  rows, whatever the carrier; the base is results/d8_dev_base.csv (LK,
  DET_SCORE 0.5, same TrackEval wrapper, same 20 sequences). The G-0017 mode
  in `gate_stats` is added like G-0016 (OC-085).
- Tracks with misses > 0 (OC-086): they are matched and snapped like any
  other track (step 2 uses all tracks). The LK step continues from the
  snapped box. Misses and reporting are unchanged, so a snapped
  unconfirmed track is still not reported until a call matches it.
- Compute reported (OC-087): the light detector's mean ms per frame from its
  cache run (batch 1, RTX 4070 Ti, the model's default min_size 800, first
  frame of each sequence excluded as warm-up). It is reported next to the
  expensive detector's mean ms per call from its cache, measured the same
  way, and next to GFLOPs from the weight metadata. The LK step is not
  timed. No net-compute claim.
- Other light models (OC-088): build only the MobileNetV3-Large-FPN path,
  with the model name as a parameter. The 320 variant shares its format and
  needs only a name; SSDlite is added only if an attempt needs it under the
  "at most once" rule.
