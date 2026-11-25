# Design Note: learned single-object tracker per track as the carrier at fixed stride 12, gated on MOT17 train

Date: 2026-11-25 · Status: approved by the owner after one builder-check round (calls OC-120..OC-130); attempt 01 model "vit" confirmed by the owner
Goal: research/goal-11-sot-carrier.md (direction 1 of K = 1, "D16")

## Hypothesis
On MOT17 train (the 7 videos with public ground truth), with the
torchvision Faster R-CNN R50-FPN v2 detector (COCO person) at a fixed
stride of 12 (all 12 phases, the same calls for both arms), the tracker
of `sdb/track.py` whose boxes are carried between calls by one OpenCV
single-object tracker per track (carrier "sot", configuration pinned on
SportsMOT train), against the same tracker with the D10 carrier
(configs/d10_attempt01.json), per-sequence 12-phase means:
1. has a higher mean HOTA;
2. has a higher mean MOTA;
3. has no more identity switches on average.

## Grounding: what was actually read or run
- `sdb/track.py` `run_sequence`: on every frame t ≥ 2 the carrier moves
  every track, misses included, before the schedule decides on a call;
  at a call, tracks are matched to detector boxes (IoU ≥ 0.3), matched
  boxes are replaced by the detection, unmatched tracks gain a miss and
  are removed after MAX_MISSES = 2 calls, unmatched detections (score ≥
  0.5) start tracks. Carrier "light" (D10) takes the LK step on grey
  frames at FLOW_SCALE, then on non-call frames snaps tracks to light
  boxes. Rows report tracks with misses == 0.
- `sdb/evaluate.py`: TrackEval MotChallenge2DBox with BENCHMARK "MOT17";
  SportsMOT sequences are laid out as `<seq>/img1`, `gt/gt.txt`,
  `seqinfo.ini`, the MOTChallenge layout MOT17 uses.
- OpenCV 4.10.0 in .venv: cv2.TrackerVit and cv2.TrackerNano exist. Models
  downloaded to data/models/sot/ (git-ignored): vittrack_2023sep.onnx
  (opencv_zoo, sha256 2990f0b7cd44d92afa48cd97db6de7be113fc1d9594fddb74e2725c10478e91d),
  nanotrack_backbone_sim.onnx (530bdd0c…2fc4) and nanotrack_head_sim.onnx
  (0d8c0637…7cd9) (HonglinChu/SiamTrackers, NanoTrack v2).
- Speed on synthetic 1280×720 frames (no dataset, no metric; scratch
  script, one OpenCV thread): update 11.30 ms (Vit) and 5.12 ms (Nano) per
  track and frame; create + init 4.52 ms (Vit) and 4.90 ms (Nano).
- results/d15_dev_attempt01.csv.timing.json: 21,409,805 LK track steps on
  the 45 train sequences × 12 phases (the D10-based arm; one pass). At the
  speeds above, one pass of "sot" is about 67 h (Vit) or 30 h (Nano) of
  one core, i.e. about 17 h or 8 h with 4 workers, A + B about 34 h or
  15 h per dev attempt.
- results/d15_dev_d10.csv: the D10 dev base, re-run at c5146eb, equal on
  every metric column to results/d10_dev_attempt01.csv.
- Not measured, and not to be measured before the pin: the "sot" carrier
  on any dataset (attempt 01 is that run); anything on MOT17 beyond
  download, layout and the two detector caches.

## The carrier — my calls (decisions-log OC-120..OC-122)
- New carrier value `"sot"` in `run_sequence`, without a light detector.
  Each track owns one OpenCV tracker. At a call, every matched track and
  every new track gets a fresh tracker initialised on the full-resolution
  BGR frame with its detection box (template reset); an unmatched track
  keeps its tracker. On every frame t ≥ 2, before the schedule, each
  track's tracker updates on the BGR frame; the box becomes the tracker's
  box if the update succeeds and its tracking score is ≥ min_score, else
  the box stays where it was and the tracker is re-initialised on that
  kept box on the same frame, so the tracker and the reported box never
  part (OC-129). Track confidence = the tracking score. Calls, matching,
  births and removal unchanged.
- Config keys exactly: `carrier` ("sot"), `model` ("vit" | "nano"),
  `min_score` (float, 0 ≤ min_score < 1). Model files are fixed paths in
  data/models/sot/; the parser refuses a model whose sha256 differs from
  the pinned values above. `parse_sot_config(path) -> (dict, sha256)`.
- Timing counters: sot_updates, sot_kept (updates whose box was not
  taken), sot_inits.
- Golden tests: carriers "lk", "light", "lkb", "lightb" byte-identical to
  HEAD before the change (existing tests plus one train sequence, phase 0,
  as D15).
- Determinism: one OpenCV thread per worker (as now), DNN backend OpenCV
  and target CPU set explicitly; the smoke runs one train sequence twice
  and requires identical tracker files before any attempt. If they differ,
  the implementer may try only settings that do not change the method
  (backend, target, thread count); if they still differ, nothing runs
  until the owner's Ruling (relaxing A == B is the owner's call) (OC-127).

## Data
- Dev: the 45 SportsMOT train sequences, all 12 phases of stride 12, each
  attempt run A and B (A == B). Dev base: results/d15_dev_d10.csv, not
  re-run (OC-123); a golden test shows the "light" path unchanged.
- Gate: MOT17 train, 7 videos, first use (OC-125). Download MOT17.zip from
  motchallenge.net; each train video appears three times (DPM, FRCNN,
  SDP) with the same images and ground truth: take the FRCNN copy, after
  checking that the img1 files of the three copies have equal sha256.
  Layout data/mot17/train/MOT17-NN/{img1, gt/gt.txt, seqinfo.ini}; caches
  runs/dets/mot17_train (R50) and runs/dets_light/mot17_train (light),
  each computed twice and matched, recorded in data_manifest. Nothing of
  D16 runs on MOT17 before the pin Ruling; the D10 arm is run on MOT17 at
  the pinned commit together with the "sot" arm. The set-up (download,
  layout, both caches twice) is done while Task 1 is implemented, before
  attempt 01 starts, so it never overlaps a dev attempt (OC-128).
- MOT17's own evaluation rules apply (TrackEval MOT17 preprocessing:
  distractor classes and zero-marked boxes are not counted). The videos
  have 14 to 30 fps; stride 12 is in frames.

## Iteration budget and pin rule (owner: up to 3 attempts; rule my call, OC-124)
- Attempt 01: model "vit", min_score 0.0 (every successful update taken;
  no fitting before the first run).
- Attempts 02 and 03, only if the previous one fails the pin rule: change
  one of model or min_score, written into the iteration log with the
  reason before the run.
- Pin rule, on dev against the dev base, per-sequence 12-phase means:
  HOTA paired bootstrap 95% CI lower bound > 0 (seed 20261125, 10,000
  resamples), mean MOTA difference > 0, mean IDSW difference ≤ 0. Stricter
  than the gates (a CI bound on 45 sequences, not a mean on 7). The first
  attempt that meets all three is pinned; none after it is run. The pin
  Ruling is recorded by the Orchestrator when proxy-d16 prints pin_ok
  True, as for D15; it applies the rule, it decides nothing (OC-130). Three
  attempts without a pass: `Direction-closed` negative, no MOT17 run, then
  the Goal 11 concept review.
- Calendar: about 34 h per Vit attempt or 15 h per Nano attempt (A + B,
  4 workers), one run at a time. If 2026-12-05 arrives with runs
  unfinished, nothing more runs until the owner's Ruling (OC-126).

## Proposed gates (MOT17 train; per sequence, 12-phase mean of results/d16_mot17_sot.csv − 12-phase mean of results/d16_mot17_d10.csv, both stride12)
- G-0035 (HOTA): mean difference > 0.
- G-0036 (MOTA): mean difference > 0.
- G-0037 (identity): mean IDSW difference ≤ 0.
- Sentinels: −1e9 (G-0035, G-0036) or +1e9 (G-0037) unless both files have
  exactly 12 stride12 rows (phases 0..11) for the same 7 sequences.
- Reported, not gated: the 95% paired bootstrap CI of each difference
  (seed 20261125), DetA, AssA, per-sequence differences.
  Bars from the owner's Goal 11 Ruling.

## Scope of claim
A pass of all three licenses: "on MOT17 train (7 videos, first use), with
this detector at a fixed stride of 12, carrying boxes between calls with
one OpenCV <model> tracker per track (configuration pinned on SportsMOT
train as the first of up to 3 attempts to meet the dev pin rule; the
number run is stated) gives a higher mean HOTA, a higher mean MOTA and no
more identity switches on average than the D10 light-detector carrier;
CIs and DetA reported". It does not license claims about call savings,
other strides, detectors or datasets, a significant difference (the gates
are means on 7 videos), or compute: the "sot" arm costs far more CPU per
frame than D10, and that cost is reported, not traded off.

## Non-goals
- Combining the tracker with the light-detector snap; changing calls,
  matching, births or removal; GPU inference of the trackers; training.

## Named risk
Players in the same kit look alike, and a Siamese or transformer tracker
can jump to another player near its target: identity switches would rise
and AssA fall against the D10 base on dev, and the pin rule fails on IDSW
or HOTA. The counters (sot_kept share) and per-sequence IDSW differences
would show it.

## Other risks
- Tracks with misses (up to 2 calls, 24 frames) keep updating and may
  drift; LK carries them too.
- Cost: a Vit attempt takes about 34 h; a host failure means resume, and
  three attempts may not fit by 2026-12-05.
- Domain shift from SportsMOT (dev) to MOT17 (gate).
- OpenCV's DNN inference may not be bit-reproducible across runs; the
  smoke checks it before any attempt.
