# Design Note: D27: Goal 20's configuration on 40 Caltech Pedestrians videos, no tuning

Date: 2026-12-23 · Status: approved (owner, 2026-12-23)
Goal: research/goal-21-caltech-replication.md

## Hypothesis
On 40 Caltech Pedestrians videos (real, 30 fps, first 900 frames each,
seeded sample among the eligible ones), with RT-DETR R50 at threshold 0.6
and D10 unchanged, scored by HOTA on every frame: (1) the CI lower bound
of 12-phase-mean D10 stride 12 − 8-phase-mean LK stride 8 HOTA is > −1;
(2) the mean IDSW difference of the same arms is ≤ 0; (3) the CI lower
bound of 8-phase-mean LK stride 8 − 12-phase-mean LK stride 12 HOTA
is > 0.

## Grounding: what was actually read or run
- https://data.caltech.edu/api/records/f6rph-90m20 ("Caltech Pedestrians",
  published 2009-06-20): licence cc-by-4.0; files data_and_labels.zip
  (11,848,898,217 B, md5 e6b96533f5d236e6c90a7311f48b4a99) and
  CaltechPedestrians.zip (52,018,026 B, code and results). The download
  link redirects to an object store that serves byte ranges to GET (a
  HEAD on the redirect target is refused with 403).
- The central directory of data_and_labels.zip, read over HTTP ranges:
  137 videos `{Train,Test}/setNN/setNN/VNNN.seq` (set00–05 Train,
  set06–10 Test; 24–113 MB each; member list with sizes and CRCs in
  data/raw/caltech/seq_members.txt) and 137 annotation files
  `annotations/annotations/setNN/VNNN.vbb`, one per video.
- All 137 .vbb files extracted (zip CRC checked) to
  data/raw/caltech/annotations/ (sha256 list
  data/raw/caltech/annotations.sha256, its own sha256 a4d342d7…226d) and
  read with `scipy.io.loadmat`: nFrame 568–2,175 (median 1,841), objLists
  of length nFrame in every file; box fields id, pos, posv, occl, lock;
  labels person 285,558, people 49,433, person? 7,793, person-fa 3,837
  boxes; no repeated id within a frame; no box with w or h ≤ 0.
- The density rule OC-197 (committed in f5103fe before any count over the
  population) leaves 62 eligible videos: exactly 40 for the sample plus
  positions 60–61 for the alignment check.
- One non-eligible video, Test/set06/V011.seq (76,764,482 B, 14 s by
  range), parsed: a Norpix header of 1,024 B (width 640, height 480,
  24 bit, image format 201 = JPEG, 1,842 frames, 30.303 fps), then per
  frame a uint32 size n, n − 4 bytes of JPEG (FFD8…FFD9) and 16 trailing
  bytes; 1,842 frames found, as the header and the .vbb nFrame say; the
  first and last decode to 480×640×3 with OpenCV. No box was compared with
  the video and no detector, tracker or metric ran on it; the file was
  deleted.
- `sdb/motsynth.py`, `scripts/d26_motsynth.sh`, gate modes G-0059..G-0061
  and research/diagnostics/d26_make_gates.py as the template.

## Data preparation (fixed before any run; my calls, OC-197..OC-202)
1. Eligible and sample: OC-197 (62 eligible). Order:
   `random.Random(20261223).sample(sorted eligible names, 62)`; the first
   40 that pass step 2 form the sample (≤ 10 skips; at 11 preparation
   stops for the owner); positions 60–61 go to the alignment check. Names
   `cNN_VNNN` (e.g. c06_V011), frame counts and checksums go to
   data_manifest/ before the gates.
2. Video: the .seq member is read over HTTP ranges (zipfile CRC), saved to
   data/raw/caltech/videos/<name>.seq with its sha256; frames 1..900 are
   the first 900 JPEGs of the file, written byte for byte (no re-encode)
   to data/caltech/<name>/img1/%08d.jpg, each decoded once with OpenCV to
   check 640×480. A header that is not Norpix/JPEG, a frame without
   FFD8…FFD9, fewer than 900 frames, or a frame count different from the
   .vbb nFrame is a skip (logged) (OC-198).
3. GT (MOT format, frames 1..900 only; vbb frame index i ↔ frame i + 1):
   `person` → class 1, conf 1; `people`, `person?` and `person-fa` →
   class 8 (distractor), conf 0, so that TrackEval's MOT17 preprocessing
   removes tracker boxes matched to them, as in MOT17 and MOTSynth; box =
   `pos` (the full box, as the amodal MOTSynth box), not clipped; id = the
   vbb id; visibility = area(posv ∩ pos)/area(pos) when occl = 1, else 1.
   No height or visibility filter (OC-199).
4. Frame alignment is checked before the gates on positions 60–61: RT-DETR
   at 0.6 on frames 1..900 and the mean best IoU of its person boxes with
   class 1 GT at frame offsets −2..+2; offset 0 must be the maximum (ties
   prefer 0), else preparation stops for the owner (OC-200).
5. Scoring on every frame through `--eval-frames` (all 1..900) and
   `--eval-gt data/caltech`, as OC-196; seqinfo.ini with seqLength 900,
   frameRate 30, imWidth 640, imHeight 480 (OC-201).
6. Layout and code: `data/caltech/<name>/{img1, gt/gt.txt, seqinfo.ini}`;
   manifests data_manifest/d27_caltech_{videos.txt, skips.txt,
   seq.sha256, gt.sha256, frames.sha256}; new module sdb/caltech.py
   (range reader for the redirecting URL, eligibility, sample order, .seq
   parser, vbb → MOT GT, prepare, align), gate modes G-0062..G-0064
   copying G-0059..G-0061 with their own constants (seed 20261223; eval
   GT = the 40 gt.txt lines), gates generated from G-0059..G-0061 by a
   copy of d26_make_gates.py, and scripts/d27_caltech.sh copying
   d26_motsynth.sh; D24–D26 code, data and gates stay untouched (OC-202).

## Run
Caches after the gates: RT-DETR R50 (A, B, compare_dets) and the light
detector (A, B) on the 40 videos; then, at `--det-score 0.6`, LK every
frame, strides 4, 8, 12, 16 (all phases) and D10 stride 12 (all phases),
A and B byte-identical, ≤ 4 workers, `taskset -c 0-6,8-11`; gates
evaluated once, with a blind recompute. Implementation smoke runs only on
positions 60–61. Expected wall time: as D26 (36,000 frames, ≈ 10 h with
one resume); GPU work (caches A and B) under 2 hours.

## Iteration budget
None. Every setting comes from Goals 18 and 20 (RT-DETR threshold 0.6,
the best of 5 on DanceTrack train1; D10 config with light threshold 0.5;
strides).

## Proposed Gates
G-0062 (HOTA CI lower bound of D10 s12 − LK s8 > −1), G-0063 (mean IDSW
difference ≤ 0), G-0064 (LK stride 8 − stride 12 HOTA CI lower bound
> 0), as G-0059..G-0061 with the 40 Caltech videos, every-frame scoring,
seed 20261223, committed after the video manifest and before any cache or
run on the 40 videos.

## Named risk
Caltech differs from PersonPath22 and MOTSynth in more than realness: a
camera in a moving car, 640×480, small pedestrians (median box height
34–54 px in the two files first read), large `people` group boxes, and
pedestrians in only part of many videos; COCO-trained RT-DETR at 0.6 may
miss many small people, which lowers HOTA in every arm and may shrink or
hide differences. Videos of one set come from one drive, so the 40 are
not independent draws, while the bootstrap treats them as such. Boxes may
have been interpolated between hand-labelled frames (not checked). Only
62 videos pass the density rule, so the sample is 40 of 62, not of 137.
A pass or fail adds a fourth domain, not a cause.

## Timing and cost numbers
None.

## Scope of claim
A pass says the Goal 18/20 configuration kept D10 at stride 12 within one
HOTA point of LK at stride 8 on 40 real Caltech videos with at least one
pedestrian per frame on average (first 900 frames, every frame scored),
with this detector, threshold and D10 configuration. Not videos with
fewer pedestrians, other detectors or thresholds, or the full stride
curve (strides 1, 4, 16 reported only).

## Non-goals
Tuning anything; the remaining frames of each video; the Caltech
detection protocol ("reasonable" subset, every 30th frame, log-average
miss rate); a dev set.

## Amendment (owner Rulings, 2026-12-23, after approval)
The OC-200 alignment check failed on positions 60–61. By the owner's
Rulings "D27 alignment: check more videos outside the sample, rule fixed
in advance" and "D27 alignment: frame shift decided per recording set"
(research/LEDGER.md), 24 informative non-sample videos were checked and
the videos of sets 00, 01, 02, 06 and 08 are prepared with img1 frame k =
.seq frame k + 1 (GT unchanged); the post-check gave offset 0 on 9 of the
10 informative videos of those sets. This replaces step 2's frame mapping
for those sets and OC-200's pass condition. The shift is recorded in
data_manifest/d27_caltech_shifts.txt and checked by `sdb.caltech verify`
before any cache.
