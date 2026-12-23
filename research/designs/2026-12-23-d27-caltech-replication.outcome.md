# Outcome: D27 (Goal 21), Goal 20's configuration on 40 Caltech Pedestrians videos (first 900 frames)

Date: 2026-12-23 · Status: closed negative within its scope (G-0062 and
G-0063 failed, G-0064 passed: a partial result); results critique blocking
(claims), decided by Ruling 2026-12-23 "D27 claims: accept the critic's
conditions".

## What was run
- No dev iteration. The configuration is Goals 18 and 20's, unchanged:
  RT-DETR R50 at score threshold 0.6 (the best of 5 thresholds on
  DanceTrack train1, Goal 17), D10 attempt 1 (configs/d10_attempt01.json,
  light threshold 0.5), LK at strides every, 4, 8, 12 and 16, D10 at
  stride 12. All phases of every stride.
- Data: 40 Caltech Pedestrians videos (real; camera in a moving car; 30 fps,
  640×480), the first 40 of a seeded sample (seed 20261223) of the 62
  videos that pass the density rule OC-197 (at least one `person` box per
  frame on average over frames 1..900, from at least 2 people), 0 skipped;
  the first 900 frames of each, 36,000 frames, copied byte for byte from
  the .seq files (data_manifest/README.md, section "Caltech Pedestrians
  (Goal 21, D27)"). GT: `person` boxes as pedestrians; `people`,
  `person?` and `person-fa` boxes as distractors; boxes not clipped, no
  height or visibility filter. Every frame scored with TrackEval (MOT17
  preprocessing).
- Frame alignment: the Design Note's check (OC-200) failed on the two
  videos at sample positions 60–61. By the owner's Rulings of 2026-12-23
  ("D27 alignment: …"), 24 informative videos outside the 40 gate videos
  were checked (23 outside the 62, plus c01_V000 at position 61),
  and the frame mapping of OC-199/OC-200 was replaced for five recording
  sets: in sets 00, 01, 02, 06 and 08 the images start at the second .seq
  frame (21 of the 40 videos); the GT is unchanged. The rule was fixed on
  videos outside the sample before the gates; `sdb.caltech verify` checks
  every frame against its .seq and the shift against the rule before any
  cache.
- Both detector caches built twice and compared (MATCH on all 40 videos
  for each, maximum box and score difference 0.0); every arm ran twice
  with identical CSVs (research/diagnostics/d27_ab_record.txt). One run, in
  one pass.
- Gates committed (e2b2696) after the video manifests and before any cache
  or run on the 40 videos; each value recomputed by a blind agent from the
  gate's metric text and the raw files, agreeing to the last digit.

## Gate results

| Gate | Quantity (per video, over 40 videos) | Value | Bar | Verdict |
|---|---|---|---|---|
| G-0062 | HOTA, D10 stride 12 − LK stride 8, paired bootstrap 95% CI lower bound | -2.126217297393028 | > −1 | failed |
| G-0063 | IDSW, D10 stride 12 − LK stride 8, mean | 0.015625000000000076 | ≤ 0 | failed |
| G-0064 | HOTA, LK stride 8 − LK stride 12, paired bootstrap 95% CI lower bound | 0.536069418364271 | > 0 | passed |

G-0062's on_fail applies: D27 closes negative. 1 of the 3 gates passed.

## Other metrics (not gated)
From `.venv/bin/python research/diagnostics/d27_reported.py` (seed
20261223; output in research/diagnostics/d27_reported_output.txt):

| D10 stride 12 − LK stride 8 | Mean [95% CI] | Videos negative |
|---|---|---|
| HOTA | −1.718 [−2.126, −1.333] (median −1.401) | 38 of 40 |
| DetA | −1.362 [−1.633, −1.102] | 39 of 40 |
| AssA | −2.298 [−3.033, −1.612] | 35 of 40 |
| MOTA | −4.554 [−5.750, −3.450] | 37 of 40 |
| IDF1 | −2.668 [−3.433, −1.944] | 36 of 40 |
| IDSW per video | +0.016 [−0.492, 0.518] | 25 of 40 |

- Mean HOTA: LK every frame 22.31, stride 4 23.29, stride 8 22.95,
  stride 12 22.22, stride 16 21.45; D10 stride 12 21.23. Per-video HOTA of
  LK every frame ranges from 0.0 to 42.0 (median 20.9); one video
  (c08_V006) scores 0 in every arm.
- Equal expensive calls (D10 stride 12 − LK stride 12): HOTA −0.989, CI
  [−1.416, −0.572], negative on 33 of 40.
- Expensive calls per video and phase: LK stride 8 113.38, LK stride 12
  and D10 stride 12 75.92. D10 ran its light detector on every frame
  without an RT-DETR call, 395,560 of 432,000 video-phase frames (91.6%).
- Subgroups (descriptive): HOTA D10 s12 − LK s8 mean −1.849 on the 21
  shifted videos and −1.574 on the 19 unshifted; −1.817 on the 17 videos
  whose post-hoc alignment peaks at offset 0 and −1.645 on the other 23
  (research/diagnostics/d27_align40.txt).

## What the result does and does not show (results critique)
- D10 at stride 12 is more than 1 HOTA point below LK at stride 8 on
  these 40 videos: the whole CI lies below −1 (upper end −1.333), and the
  critic found the same under other bootstrap seeds, a t-interval, a
  bootstrap over the 9 recording sets and every alignment subgroup (Ledger
  2026-12-23, "D27 results critique"); the mean difference is also below
  −1 in both shift subgroups (−1.849 and −1.574).
- No IDSW difference was shown. G-0063 failed by +0.016 switches per
  video, with a CI from −0.49 to +0.52; D10 had fewer switches on 25
  videos and more on 11, and the sign flips between the shifted and
  unshifted subgroups. This does not mean that D10 has more identity
  switches. Counted switches also depend on how many boxes are matched
  (DetA is 1.36 lower for D10).
- The gap is not only the sparser stride: at equal stride and equal
  RT-DETR calls, D10 is 0.99 HOTA below LK at stride 12. D10 also runs its
  light detector on every frame without an RT-DETR call; no timing was
  compared.
- The GT is not shown to be aligned frame for frame. The per-set shift was
  fixed on videos outside the sample; on the 40 the post-hoc check peaks
  at offset 0 on 17, often on flat curves. In each of these subgroups the
  mean HOTA difference D10 stride 12 − LK stride 8 is below −1 (−1.817 and
  −1.645) and the mean LK stride 8 − stride 12 difference is above 0
  (+0.760 and +0.707); the IDSW difference changes sign between subgroups
  (above). All arms are scored against the same GT.
- Scope of the regime: HOTA is low (LK every-frame median 20.9). That
  RT-DETR at 0.6 misses Caltech's small pedestrians is a hypothesis, not
  tested here (one video, c08_V006, has no RT-DETR box at 0.6 on its GT,
  per the critique); the HOTA gap
  is larger on the videos that score higher (correlation −0.57 with LK
  every-frame HOTA). The 40 videos come from 9 recording sets, and videos
  of one set are related.
- Across the external datasets tested with this bar, it passed on 1 of 3:
  on synthetic MOTSynth (Goal 20), not on PersonPath22 (Goals 18 and 19)
  and not on Caltech. Caltech differs from PersonPath22 in every-frame
  versus key-frame scoring and from both in camera (a moving car) and
  resolution (640×480), and, by the Design Note's reading of two files, in
  pedestrian size; none of these was tested, so this does not attribute
  the contrast to real versus synthetic video; any explanation is a
  hypothesis.
- LK lost HOTA from stride 8 to stride 12 (G-0064; mean +0.729, 2 of 40
  negative). Only the step from stride 8 to stride 12 was gated; the mean
  HOTA of LK is not monotone in calls (every frame 22.31 is below strides
  4 and 8).

## Scope
RT-DETR R50 at threshold 0.6 (best of 5 on DanceTrack train1), D10
attempt 1 (light threshold 0.5), 40 of the 62 Caltech Pedestrians videos
that pass OC-197, first 900 frames each, every frame scored against
unclipped GT without a height or visibility filter, with the per-set frame
shift of the owner's Rulings, one run, three gates without multiplicity
correction. Not covered: real video in general, Caltech videos with fewer
pedestrians, other detectors or thresholds, other D10 settings, the rest
of each clip, compute or time. G-0064 covers only the step from stride 8
to stride 12.
