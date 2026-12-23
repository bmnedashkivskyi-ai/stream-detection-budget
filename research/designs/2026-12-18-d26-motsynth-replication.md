# Design Note: D26: Goal 18's configuration on 40 MOTSynth videos, no tuning

Date: 2026-12-18 · Status: approved (owner, 2026-12-18)
Goal: research/goal-20-motsynth-replication.md

## Hypothesis
On 40 MOTSynth videos (synthetic, 20 fps, first 900 frames each, seeded
sample), with RT-DETR R50 at threshold 0.6 and D10 unchanged, scored by
HOTA on every frame: (1) the CI lower bound of 12-phase-mean D10 stride
12 − 8-phase-mean LK stride 8 HOTA is > −1; (2) the mean IDSW difference
of the same arms is ≤ 0; (3) the CI lower bound of 8-phase-mean LK stride
8 − 12-phase-mean LK stride 12 HOTA is > 0.

## Grounding: what was actually read or run
- https://motchallenge.net/data/ (archived static site, no login):
  MOTSynth_1.zip (66,076,207,858 B), MOTSynth_2.zip (63,655,769,938 B),
  MOTSynth_3.zip (50,891,671,383 B), MOTSynth_mot_annotations.zip
  (607,592,941 B); the server answers `Accept-Ranges: bytes`. Licence on
  the MOTChallenge page: CC BY-NC-SA 3.0.
- MOTSynth_mot_annotations.zip downloaded to data/raw/motsynth (sha256
  1b91a8f5bb63fc3f397caceebe50928e23843ee5703a3b4db9f7b00e9da3486f):
  764 sequences `mot_annotations/<NNN>/gt/gt.txt` + seqinfo.ini (all
  frameRate 20, seqLength 1800, 1920×1080). gt.txt columns: frame, id
  (0-based), x, y, w, h, flag, class, visibility, then 3 world
  coordinates. Over all 764 files: (flag 1, class 1) 33,019,863 rows,
  (flag 0, class 8) 377,276 rows, nothing else; no repeated id within a
  frame; no box with w or h ≤ 0; frame range 1..1800 in 741 files, ending
  earlier in a few (1739, 1706, 1773) and starting at 3 in one.
- The three video archives' central directories, read over HTTP ranges:
  256 + 256 + 252 = 764 members `MOTSynth_k/<NNN>.mp4`, deflate, 87–490 MB
  each. One member (MOTSynth_1/051.mp4) fetched by range (CRC checked by
  zipfile, 9 s) and decoded with `cv2.VideoCapture`: 1,800 frames,
  20 fps, 1920×1080; its GT spans frames 1..1800. No box was compared with
  the video and no tracker or metric ran on it; the file was deleted.
- `sdb/evaluate.py` (TrackEval MOT17 preprocessing: class 1 scored,
  distractor classes 2, 7, 8, 12 removed with matched tracker boxes) and
  the D24 tooling (`sdb.personpath`, `scripts/d24_pp22.sh`, gate modes
  G-0053..G-0055) as the template.

## Data preparation (fixed before any run; my calls, OC-190..OC-195)
1. Eligible: the 764 sequence ids present in both the annotation zip and a
   video archive. Sample: `random.Random(20261218).sample(sorted ids,
   len)`; take them in that order and keep the first 40 that pass step 2
   (≤ 10 skips; at 11 preparation stops for the owner). Names, frame
   counts and checksums go to data_manifest/ before the gates (OC-190).
2. Video: the member is read from its archive over HTTP ranges (zipfile
   CRC check), saved to data/raw/motsynth/videos/<NNN>.mp4 with its sha256;
   the first 900 frames are decoded with OpenCV to
   data/motsynth/<NNN>/img1/%08d.jpg (JPEG quality 95), twice, per-frame
   sha256 compared. A video that decodes fewer than 900 frames, or whose GT
   has no row on frame 1 or ends before frame 900, is skipped (logged)
   (OC-191).
3. GT (MOT format, frames 1..900 only): rows copied with id + 1 (1-based);
   (flag 1, class 1) → class 1, conf 1; (flag 0, class 8) → class 8
   (distractor), conf 0, as in MOT17; visibility kept; the world
   coordinates dropped; boxes not clipped. Any other (flag, class) or a
   repeated id in a frame stops preparation (OC-192).
4. Frame alignment is checked before the gates on two eligible videos
   outside the 40 (sample positions 60–61): RT-DETR at 0.6 on frames 1..900
   and the mean best IoU of its person boxes with class 1 GT at frame
   offsets −2..+2; offset 0 must be the maximum, else preparation stops
   for the owner. This reads boxes of non-sample videos only (OC-193).
5. Scoring on every frame (MOTSynth is fully annotated): run_schedules as
   for DanceTrack, no key frames; seqinfo.ini with seqLength 900, frameRate
   20 (OC-194).
6. Layout and code: `data/motsynth/<NNN>/{img1, gt/gt.txt, seqinfo.ini}`;
   manifests data_manifest/d26_motsynth_{videos.txt, skips.txt, gt.sha256,
   frames.sha256, rtdetr.sha256, light.sha256}; new module
   sdb/motsynth.py (eligible, sample order, range fetch, prepare), gate
   modes G-0059..G-0061 copying G-0053..G-0055 with their own constants
   (seed 20261218; no key frames; eval GT = the 40 gt.txt lines), and
   scripts/d26_motsynth.sh copying d24_pp22.sh; D24/D25 code, data and
   gates stay untouched (OC-195).

## Run
Caches after the gates: RT-DETR R50 (A, B, compare_dets) and the light
detector (A, B) on the 40 videos; then, at `--det-score 0.6`, LK every
frame, strides 4, 8, 12, 16 (all phases) and D10 stride 12 (all phases),
A and B byte-identical, ≤ 4 workers; gates evaluated once, with a blind
recompute. Implementation smoke runs only on sample positions 60–61.
Expected wall time: about 36,000 frames, as D24 (6 h 22 min for 30,258
frames); GPU work (caches A and B) about 2 hours.

## Iteration budget
None. Every setting comes from Goal 18 (RT-DETR threshold 0.6 pinned on
DanceTrack train1, D10 config with light threshold 0.5, strides).

## Proposed Gates
G-0059 (HOTA CI lower bound of D10 s12 − LK s8 > −1), G-0060 (mean IDSW
difference ≤ 0), G-0061 (LK stride 8 − stride 12 HOTA CI lower bound
> 0), as G-0053..G-0055 with the 40 MOTSynth videos, every-frame scoring,
seed 20261218, committed after the video manifest and before any cache or
run on the 40 videos.

## Named risk
MOTSynth is synthetic: rendered people, weather and night scenes, often
dense crowds and many small or distant pedestrians (class 1 rows include
boxes with visibility near 0). COCO-trained detectors may behave
differently from real video, and the first 900 frames may not represent
the whole clip. A pass or fail here adds a third domain, not a cause.

## Timing and cost numbers
None.

## Scope of claim
A pass says the Goal 17/18 configuration kept D10 at stride 12 within one
HOTA point of LK at stride 8 on 40 synthetic MOTSynth videos (first 900
frames, every frame scored), with this detector, threshold and D10
configuration. Not real video, other detectors or thresholds, or the full
stride curve (strides 1, 4, 16 reported only).

## Non-goals
Tuning anything; the remaining 900 frames of each clip; MOTSynth's other
annotations (masks, keypoints, depth); a dev set.
