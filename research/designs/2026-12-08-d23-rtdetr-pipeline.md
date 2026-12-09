# Design Note: D23: RT-DETR as the expensive detector, threshold pinned on train1, D10 and the LK stride curve on DanceTrack train2

Date: 2026-12-08 · Status: approved (owner, 2026-12-08)
Goal: research/goal-17-rtdetr-pipeline.md

## Hypothesis
With RT-DETR R50 (PekingU/rtdetr_r50vd, COCO-only weights, person class)
at the score threshold pinned on train1, on DanceTrack train2: (1) the
lower bound of the paired bootstrap 95% CI of per-sequence 12-phase-mean
D10 stride 12 − 8-phase-mean LK stride 8 HOTA is > −1; (2) the mean IDSW
difference of the same arms is ≤ 0; (3) the lower bound of the CI of
8-phase-mean LK stride 8 − 12-phase-mean LK stride 12 HOTA is > 0.

## Grounding: what was actually read or run
- `sdb/detect.py`: caches per sequence an npz with boxes (x1, y1, x2, y2,
  full resolution), scores, frame, n_frames, ms_per_frame (frame 1 included
  in the array; the project's timing statistics exclude it), person class
  only, all detections with score ≥ MIN_SCORE 0.05 ("the tracker applies
  its own threshold"); `--model` selects torchvision models; caches are
  built twice and compared with `sdb.compare_dets` (0.01 px, 1e-4).
- `sdb/track.py`: `DET_SCORE = 0.5` filters detections at calls
  (`keep = dets["scores"] >= DET_SCORE`, line ~855) for LK, D10 ("light")
  and the other carriers; the light detector's own threshold is
  `light_score` in the carrier config (D10: configs/d10_attempt01.json).
- Light caches for D10 exist for train1 and train2
  (runs/dets_light/{train1,train2}, sha256 in data_manifest/README.md);
  their detector (torchvision MobileNetV3-Large-FPN, COCO) is unchanged.
- `sdb/run_schedules.py` runs schedules every, stride4/8/12/16 (all
  phases), with `--tracker lk|light`, A/B by the run scripts.
- RT-DETR model card (Ledger 2026-12-08 · Ruling · Goal 17 detector):
  `RTDetrForObjectDetection` / `RTDetrImageProcessor` from Hugging Face
  transformers; not installed in .venv yet.
- No RT-DETR output exists in this project.

## Design
1. **Detector.** `sdb/detect.py --model rtdetr_r50vd`: transformers
   `RTDetrForObjectDetection.from_pretrained("PekingU/rtdetr_r50vd",
   revision=<pinned commit>)` with its own `RTDetrImageProcessor`, boxes
   post-processed to the original frame size, person class only (the
   checkpoint's own `id2label` "person" id), score ≥ MIN_SCORE 0.05, same
   npz format with `model = "rtdetr_r50vd"`; existing caches stay
   byte-identical. transformers is pinned to one version in
   requirements.txt; weights revision and sha256 recorded in
   data_manifest/README.md with the licence (Apache-2.0).
2. **Threshold.** `run_sequence(..., det_score=DET_SCORE)` and
   `run_schedules --det-score X` (default 0.5 = current behaviour, byte
   identical); the light detector's threshold is untouched. `det_score`
   goes into the run meta and the resume fingerprint; the G-0050..G-0052
   modes return their sentinel unless every input CSV's meta has the
   pinned `det_score` and the RT-DETR cache sha256 of train2 (my call,
   OC-169).
3. **Dev sweep (practice 6, Ruling 2026-12-08).** RT-DETR caches for
   train1 (A, B); LK, detection on every frame, thresholds {0.3, 0.4, 0.5,
   0.6, 0.7}, A and B; pinned threshold = highest mean per-sequence HOTA
   (ties: lower). Orchestrator's pin `Ruling` with the five values. The
   pin stands whatever the shape (an edge value 0.3 or 0.7, or a flat
   curve, is recorded in the Ruling, not extended; my call, OC-170).
   Dev is all 20 train1 sequences, as in Goal 16 (LK has no trained
   parameters; the 15 were D6 training data); data_manifest/README.md
   gets a line saying so (OC-171).
4. **Gates committed** (G-0050 HOTA non-inferiority, G-0051 IDSW, G-0052
   stride 8 − stride 12), each naming the pinned threshold and its output
   files, seed 20261208; new modes in `sdb/gate_stats.py` (G-0052 compares
   two schedules of the same LK arm).
   RT-DETR runs in fp32 with TF32 off and cuDNN deterministic settings
   (`--deterministic`) for every cache; A and B must match within
   `sdb.compare_dets` tolerances (0.01 px, 1e-4); a mismatch stops for the
   owner, no tolerance change (my call, OC-172).
5. **Gate run.** Only then: RT-DETR caches for train2 (A, B, compare_dets);
   on train2 with the pinned threshold, LK every frame, stride 4, 8, 12, 16
   (all phases) and D10 stride 12 (all phases), A and B byte-identical,
   ≤ 4 workers. Gates evaluated once each.

## Named risk
RT-DETR's scores are calibrated unlike Faster R-CNN's: one threshold
serves association and births of every arm, and the best threshold for
every-frame LK may suit stride 12 poorly (more false births between rare
calls), which would hurt LK stride 12 and D10 differently. Seen as a large
gap in IDSW or MOTA between arms, and in the dev sweep as a sharp HOTA
peak. A second risk: transformers' post-processing changes boxes between
versions; the version is pinned and A == B checked.

## Iteration budget
Dev: the 20 DanceTrack train1 sequences (disjoint from train2 and val).
N = 5 threshold variants, run together (practice 6), varied: the RT-DETR
score threshold only; selection rule: highest mean per-sequence HOTA of
LK every frame. No D10 or stride run on dev; nothing else varied. No
proxy criterion: the pin is the selection; the gates are on train2.

## Proposed Gates
- G-0050: HOTA, lower bound of the paired bootstrap 95% CI (10,000
  resamples over the 20 train2 sequences, seed 20261208) of per-sequence
  12-phase-mean D10 stride 12 − 8-phase-mean LK stride 8 > −1 (the
  G-0047 bar). Sentinel −1e9 unless the sequence list equals train2's 20.
- G-0051: IDSW, mean over sequences of the same difference ≤ 0 (the
  G-0048 bar). Sentinel +1e9.
- G-0052: HOTA, lower bound of the CI (same resampling, seed 20261208)
  of per-sequence 8-phase-mean LK stride 8 − 12-phase-mean LK stride 12
  > 0. Sentinel −1e9.
Committed after the pin Ruling, before any RT-DETR train2 output exists.

## Timing and cost numbers
None reported as results. The RT-DETR caches store ms_per_frame; it is
not used in any claim of this direction.

## Scope of claim
A pass says: with RT-DETR R50 at the pinned threshold (best of 5 on
train1) and the unchanged D10 configuration and light detector, on
DanceTrack train2 (second gate use; the Faster R-CNN result of the same
comparison there was known), D10 at stride 12 was not worse than LK at
stride 8 by more than one HOTA point at the CI bound, not worse in IDSW
on average, and LK lost HOTA from stride 8 to stride 12. It does not
cover other detectors, thresholds, the whole stride curve (strides 1, 4,
16 are reported only) or other data.

## Non-goals
Tuning D10 for RT-DETR; changing the light detector; timing; other
splits.
