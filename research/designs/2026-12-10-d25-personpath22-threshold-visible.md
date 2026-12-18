# Design Note: D25: D10's light threshold pinned on PersonPath22 dev videos, gated on 40 new videos against amodal and visible boxes

Date: 2026-12-10 · Status: approved (owner, 2026-12-10)
Goal: research/goal-19-personpath22-threshold-visible.md

## Hypothesis
With RT-DETR R50 at 0.6 and D10 changed only in its light threshold,
pinned on 20 PersonPath22 dev videos: on 40 new PersonPath22 videos,
scored by HOTA on the annotated key frames, (1) the CI lower bound of
12-phase-mean D10 stride 12 − 8-phase-mean LK stride 8 is > −1 against
amodal boxes; (2) the same is > −1 against visible boxes; (3) the CI
lower bound of D10 stride 12 at the pinned threshold − D10 stride 12 at
0.5 is > 0 against amodal boxes.

## Grounding: what was actually read or run
- D24 (Goal 18): sdb/personpath.py (eligible 173 videos, sample order
  seed 20261209, frames, amodal GT, key frames), run_schedules
  `--eval-frames/--eval-gt`, scripts/d24_pp22.sh, gate modes
  G-0053..G-0055; positions 0–39 are the D24 gate videos; positions 60–62
  were read (bbcheck) or run (script smoke on 60 and 61).
- configs/d10_attempt01.json: light_model mobilenet_v3_large_fpn,
  light_score 0.5, snap_iou 0.5, snap replace, amb_iou 0.3. The light
  caches store boxes from score 0.05 up (read on runs/dets_light/pp22,
  a D24 gate video's cache, file structure and minimum score only), so
  thresholds 0.3–0.7 need no new light detection.
- data/raw/personpath22/anno_visible.zip (238 files, same "gluoncv
  motion" structure as amodal). Read on one dev video (position 40,
  uid_vid_00185) only: 116 annotated frames in both files, the same set;
  2,591 amodal and 2,324 visible (frame, id) pairs, 2,318 in both (visible
  drops mostly occluded people; 6 visible-only pairs); the same label keys.

## Data preparation (my calls, OC-185..OC-188)
1. Dev: positions 40–59 of the sample order, prepared with `sdb.personpath
   prepare --start 40 --n 20` (same steps and skip rules as D24); a skipped
   video is replaced by the next position below 60 only if one is left,
   else the dev set is smaller and the Ledger says so (OC-185).
2. Gate: `prepare --start 63 --n 40` (positions 63 onward, skipping as in
   D24, at most 10 skips); names, frame checksums and GT checksums in
   data_manifest before the gates are committed (OC-186).
3. Visible GT: the visible file converted with the D24 class rules
   (reflection → 12, crowd → 8, person on/in vehicle → 2, else 1) on the
   amodal key frames; a visible entity on a frame outside the key-frame
   list is dropped and counted in the manifest. Key-frame GT trees
   data/personpath22_kf (amodal) and data/personpath22_kfv (visible), both
   checksummed (OC-187).
4. Thresholds: five configs equal to configs/d10_attempt01.json except
   light_score ∈ {0.3, 0.4, 0.5, 0.6, 0.7}; the 0.5 config is the existing
   file (OC-188).

## Run
- Dev (after this note's approval, before any gate exists): RT-DETR and
  light caches on the 20 dev videos (A/B compared); D10 stride 12 at the 5
  thresholds (all 12 phases) and LK stride 8 (all 8 phases, reported only),
  at --det-score 0.6, scored on key frames against amodal boxes; one run,
  A == B. Pin: the threshold with the highest mean over videos of the
  12-phase-mean D10 HOTA; ties to the threshold nearest 0.5. Recorded as
  a Ruling with all 5 means (exploratory).
- Gates committed after the pin and the gate-data manifest, before any
  cache or run on the 40 gate videos.
- Gate run: caches A/B on the 40 videos; LK stride 8, LK stride 12
  (reported), D10 stride 12 at the pinned threshold and at 0.5, each
  scored against amodal and visible key-frame GT; A and B byte-identical,
  ≤ 4 workers; gates evaluated once with a blind recompute.

## Iteration budget
One series of 5 thresholds on the dev videos (best of 5). No other
setting is changed: RT-DETR threshold 0.6, snap_iou, snap, amb_iou and
strides as in Goal 18.

## Proposed Gates
Seed 20261210, 40 gate videos, paired bootstrap over videos as G-0053:
- G-0056: HOTA CI lower of D10 s12 (pinned) − LK s8, amodal > −1.
- G-0057: the same against visible boxes > −1.
- G-0058: HOTA CI lower of D10 s12 (pinned) − D10 s12 at 0.5, amodal > 0;
  withdrawn before any gate data if the pin is 0.5.

## Named risk
The pin is best of 5 on 20 videos; if the dev means differ by less than
their noise the pinned threshold may not help on the gate videos (G-0058
tests that). Visible boxes change which people count; a pass only on
visible would mean D10 loses mainly on occluded people, not that it
tracks better. Domain remains uncontrolled.

## Timing and cost numbers
None.

## Scope of claim
RT-DETR R50 at 0.6, D10 with the pinned light threshold, these 40
PersonPath22 videos, key-frame HOTA against amodal and visible boxes,
one run. Not the RT-DETR threshold, other D10 settings, other datasets.

## Non-goals
Tuning the RT-DETR threshold, snap or association settings; per-frame
scoring (not annotated); revisiting the Goal 18 videos.
