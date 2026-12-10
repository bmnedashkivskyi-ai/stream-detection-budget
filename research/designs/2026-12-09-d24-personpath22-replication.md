# Design Note: D24: Goal 17's configuration on 40 PersonPath22 videos, no tuning

Date: 2026-12-09 · Status: approved (owner, 2026-12-09)
Goal: research/goal-18-personpath22-replication.md

## Hypothesis
On 40 PersonPath22 videos (24–30 fps, redistributable, seeded sample),
with RT-DETR R50 at threshold 0.6 and D10 unchanged, scored by HOTA on the
annotated key frames against amodal GT: (1) the CI lower bound of
12-phase-mean D10 stride 12 − 8-phase-mean LK stride 8 HOTA is > −1;
(2) the mean IDSW difference of the same arms is ≤ 0; (3) the CI lower
bound of 8-phase-mean LK stride 8 − 12-phase-mean LK stride 12 HOTA is > 0.

## Grounding: what was actually read or run
- PersonPath22 (s3://tracking-dataset-eccv-2022/dataset/, public, no
  credentials): annotation/anno_amodal.zip (236 JSON files, one per video,
  "gluoncv motion dataset" format: metadata {fps, number_of_frames,
  resolution, duration, data_path}; entities {bb, blob.frame_idx, id,
  labels, confidence, time}); splits.json (train 138, test 98);
  raw_data/videos.zip (12.2 GB, mp4). Licence CC BY-NC 4.0 (data), the
  authors ask that the data not be used to identify people. Read from
  metadata only: fps counts 24: 103, 30: 84, 25: 24, 15: 16, 50: 4, 60: 4,
  29: 1; 212 videos at 24–30 fps, 701.7 frames on average (124 to 4,203);
  annotated frames mostly every 4–6 frames (about 5 per second). Entity
  label keys: person, fully_occluded, sitting_person,
  person_in_background, standing_person, severly_occluded_person, crowd,
  person_on_open_vehicle, reflection, person_in_vehicle. No box was read.
- `sdb/evaluate.py`: TrackEval MotChallenge2DBox, BENCHMARK MOT17, default
  preprocessing (tracker boxes matched to GT of distractor classes 2, 7, 8,
  12 are removed with those GT boxes; class 1 = pedestrian is scored).
- No ffmpeg on the host; OpenCV (`cv2.VideoCapture`) decodes mp4.
- Goal 17 tooling: `sdb.detect --model rtdetr_r50vd --deterministic`,
  light caches with `--model mobilenet_v3_large_fpn`, `run_schedules
  --det-score`, scripts/d23_train2.sh, gate modes in sdb/gate_stats.py.

## Data preparation (fixed before any run; my calls, OC-174..OC-178)
1. Eligible videos: in videos.zip, fps rounded in {24, 25, 29, 30}, with an
   amodal annotation file. Sample: `random.Random(20261209).sample(sorted
   eligible uids, len)`; take them in that order and keep the first 40 that
   pass step 2 (a video whose decoded frame count differs from its metadata
   number_of_frames is skipped, logged). The 40 names, their frame counts and
   checksums go to data_manifest/README.md before the gates (OC-174).
2. Frames: `cv2.VideoCapture` decodes every frame to
   `data/personpath22/<uid>/img1/%08d.jpg` (JPEG quality 95), twice, byte
   compared; seqinfo.ini with the frame count, frame rate and size (OC-175).
3. GT (MOT format, `gt/gt.txt`, frame = frame_idx + 1): amodal boxes; class
   from labels: person_in_vehicle and person_on_open_vehicle → 2
   (person on vehicle), reflection → 12, crowd → 8 (distractor), every other
   entity → 1 (pedestrian), all with conf 1, visibility 1 — so TrackEval's
   MOT17 preprocessing treats them as it treats MOT17's distractors (OC-176).
4. Key frames: the frames that carry at least one annotated entity of any
   class. An annotated frame with nobody on it cannot be told apart from an
   unannotated one and is left out (limitation, OC-177).
5. Evaluation on key frames: `run_schedules --eval-frames <json>` (new,
   default off and byte-identical): the tracker runs on every frame; before
   TrackEval its rows are kept only on the sequence's key frames and the key
   frames are renumbered 1..K in tracker output and GT alike (seqLength K for
   evaluation only) (OC-178).

## Builder-check calls (OC-179..OC-184)
- Class precedence per entity (labels are a dict of several keys):
  reflection → 12, else crowd → 8, else person_in_vehicle or
  person_on_open_vehicle → 2, else → 1. sitting_person and standing_person
  stay 1: they are people a tracker should follow; MOT17's static_person
  class is not used. A label key outside the ten listed stops preparation
  for the owner (OC-179).
- `bb` is checked as [x, y, w, h] on eligible videos outside the 40 before
  any conversion (boxes inside the frame size, time = frame_idx / fps);
  GT is written unclipped (amodal, as MOT17); ids + 1 (1-based). A video
  with a repeated id in one frame is skipped like a frame-count mismatch
  (OC-180).
- Skips: at most 10 in total; at 11, preparation stops for the owner. The
  decoded count is the number of frames read until the decoder returns
  none; pass B decodes again and compares per-frame sha256 in memory
  (OC-181).
- Layout: `data/personpath22/<uid>/` holds img1, full-frame gt/gt.txt and
  seqinfo.ini (seqLength N) for tracking; `data/personpath22_kf/<uid>/gt/gt.txt`
  holds the renumbered key-frame GT (seqLength K) for scoring;
  `data/personpath22/keyframes.json` = {uid: [frame numbers]}; its sha256
  enters the run meta and fingerprint. The CSV keeps its columns: `frames`
  is N, `calls` counts calls over all N frames (OC-182).
- Gate code: new modes G-0053..G-0055 copy the D23 logic with their own
  constants (seed 20261209; sequence list read from
  data_manifest/d24_pp22_videos.txt; RT-DETR and light manifests
  data_manifest/d24_pp22_rtdetr.sha256 and d24_pp22_light.sha256); D23
  code and G-0050..G-0052 stay untouched. A new runner scripts/d24_pp22.sh
  follows d23_train2.sh (committed gates and headings in HEAD, PIN 0.6,
  caches A/B, manifests before runs) (OC-183).
- Arms as Goal 17 (LK every, 4, 8, 12, 16; D10 12), all scored on key
  frames; D10 config and both thresholds unchanged (OC-184).

## Run
Caches after the gates: RT-DETR (A, B, compare_dets) and the light
detector (A, B) on the 40 videos; then, at `--det-score 0.6`, LK every
frame, strides 4, 8, 12, 16 (all phases) and D10 stride 12 (all phases),
A and B byte-identical, ≤ 4 workers; gates evaluated once. Implementation
smoke runs only on eligible videos outside the 40.

## Iteration budget
None. Every setting comes from Goal 17 (threshold 0.6 pinned on DanceTrack
train1, D10 config, strides).

## Proposed Gates
G-0053 (HOTA CI lower bound > −1), G-0054 (mean IDSW difference ≤ 0),
G-0055 (LK stride 8 − stride 12 HOTA CI lower bound > 0), as G-0050..G-0052
with the 40 PersonPath22 videos, key-frame evaluation, seed 20261209,
committed after the manifest and before any cache or run on the 40 videos.

## Named risk
Key-frame HOTA at about 5 per second, mixed scenes (static cameras,
crowds, vehicles) and frame rates of 24–30 fps differ from DanceTrack; the
light detector's fixed threshold and RT-DETR's 0.6 were never checked
here. A fail may reflect the domain; seen in per-video spread and in
which arm loses.

## Timing and cost numbers
None.

## Scope of claim
A pass says the Goal 17 result held on 40 PersonPath22 videos never used
before, with this detector, threshold and D10 configuration, evaluated on
annotated key frames with amodal GT. Not other fps, detectors or the full
stride curve (strides 1, 4, 16 reported only).

## Non-goals
Tuning anything; videos outside 24–30 fps; external (non-redistributable)
videos; visible-box GT.
