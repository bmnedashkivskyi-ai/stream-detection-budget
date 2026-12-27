# Design Note: D28 (Goal 22), is the light detector's quality why D10 fails on PersonPath22 and Caltech?

Date: 2026-12-25 · Status: approved (2026-12-27) · Goal: research/goal-22-cause-diagnosis.md

## Hypothesis
D10 re-anchors LK tracks to the light detector (MobileNetV3-Large FPN at
0.5) on every non-call frame. If that detector finds fewer of the
pedestrians, or more false ones, on PersonPath22 and Caltech than on
MOTSynth, re-anchoring would pull boxes off the targets and cost HOTA
there. Replacing the light boxes by RT-DETR's boxes (the expensive
detector, at its operating threshold 0.6) removes the light detector's
quality as a factor while keeping D10's mechanism unchanged. If D10 then
reaches LK at stride 8, light-detector quality is enough to explain the
failure; if it does not, the loss comes at least partly from the
re-anchoring itself.

## Grounding: what was actually read or run
- results/d24_pp22_{lk,d10}.csv, results/d26_motsynth_{lk,d10}.csv,
  results/d27_caltech_{lk,d10}.csv: per sequence × schedule × phase rows
  (HOTA, DetA, AssA, MOTA, IDF1, IDSW).
- Their .meta.json argv: D10 ran as `sdb.run_schedules --tracker light
  --light-dets runs/dets_light/<set> --carrier-config
  configs/d10_attempt01.json --schedules stride12 --dets
  runs/dets_rtdetr/<set> --det-score 0.6 --eval-frames <kf> --eval-gt
  <gt>` (PersonPath22: key frames, amodal tree data/personpath22_kf;
  MOTSynth and Caltech: every frame).
- runs/dets_rtdetr/<set>/*.npz and runs/dets_light/<set>/*.npz hold boxes,
  scores (floor 0.05) and frame for every frame, with the model name in
  `model` (rtdetr_r50vd, mobilenet_v3_large_fpn).
- sdb/run_schedules.py checks only that the light cache's `model` equals
  the config's `light_model` (lines 594–600); sdb/track.py
  parse_light_config takes carrier, light_model, light_score, snap_iou,
  snap, amb_iou. So the substitution needs a config file and no code
  change.

## Arms (fixed before any run; my calls, OC-203..OC-207)
- D10rt: D10 at stride 12, all 12 phases, on each of the three sets, with
  configs/d28_light_rtdetr.json = configs/d10_attempt01.json except
  `light_model: "rtdetr_r50vd"` and `light_score: 0.6`, and `--light-dets
  runs/dets_rtdetr/<set>`. Every other argument as the original D10 run.
  Run twice (A and B), accepted when the CSVs and tracker outputs are
  byte-identical; at most 4 workers, `taskset -c 0-6,8-11`.
- Existing arms reused as they are: LK stride 8, LK every frame and D10
  stride 12 of Goals 18, 20 and 21.

## Measurements (descriptive; my calls)
Per video, on the scored frames (PersonPath22 key frames, else every
frame) and against the scored ground truth:
- for each detector at its operating threshold (light 0.5, RT-DETR 0.6):
  recall = matched pedestrian boxes (class 1) / pedestrian boxes, one-to-one
  Hungarian matching per frame at IoU ≥ 0.5; precision = matched
  detections / detections, after removing detections that match a
  distractor box (classes 2, 7, 8, 12) at IoU ≥ 0.5;
- recall by GT box height: < 50 px, 50–100 px, ≥ 100 px; and the share of
  GT boxes in each bin;
- Spearman correlation, within each set, between light recall and the
  per-video HOTA difference D10 s12 − LK s8.

## Decision rule (fixed before any run)
Per video, 12-phase-mean D10rt and D10 stride 12, 8-phase-mean LK stride
8; paired bootstrap over the 40 videos, 10,000 resamples,
`numpy.random.default_rng(20261225)`, 2.5 / 97.5 percentiles.
- S = D10rt − D10 (HOTA): what better light boxes add.
- G = D10rt − LK s8 (HOTA): the gap left.
For PersonPath22 and for Caltech separately:
- **sufficient**: G's CI lower bound > −1 and S's CI lower bound > 0;
- **partial**: S's CI lower bound > 0 and G's CI lower bound ≤ −1;
- **not shown**: S's CI lower bound ≤ 0.
MOTSynth is the control: S and G are reported, no outcome.
The direction is positive if both failing sets are "sufficient", negative
if neither is, mixed otherwise. All of it is exploratory, on data whose
gate results are known.

## Iteration budget
One attempt; no settings are varied. The RT-DETR threshold for the
substitution is its operating threshold, 0.6; no other threshold is run.

## Proposed Gates
None (exploratory; reuse rule).

## Named risk
- D10rt gets expensive-detector boxes on every frame, so it is a
  diagnostic, not a usable arm, and is close to LK every frame with D10's
  snapping; LK every frame is reported next to it.
- RT-DETR at 0.6 itself misses small pedestrians on Caltech (hypothesis in
  Goal 21); if so D10rt cannot reach LK s8 there for that reason, and
  "partial" or "not shown" would then not clear the light detector. The
  recall measurements by height are there to read this.
- Calibration differs: 0.6 on RT-DETR is not the same operating point as
  0.5 on the light detector.

## Timing and cost numbers
CPU only: the D10 arm of Goal 21 took a fraction of its 100-minute gate
run; three sets × two copies are estimated at under 4 CPU-hours.
Measurements: minutes. 0 GPU-hours.

## Scope of claim
These 120 videos, RT-DETR R50 at 0.6, D10 attempt 1 with the light
detector replaced only in D10rt, one run, exploratory on used data. Not
covered: other light detectors, other thresholds, other carriers, why the
datasets differ in detector quality.

## Non-goals
Tuning D10 or any detector; new data; timing.
