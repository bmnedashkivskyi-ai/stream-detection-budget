# Outcome: D26 (Goal 20), Goal 18's configuration on 40 MOTSynth videos (first 900 frames)

Date: 2026-12-19 · Status: closed positive within its scope (G-0059,
G-0060 and G-0061 passed); results critique blocking (claims), decided by
Ruling 2026-12-19 "D26 claims: accept the critic's conditions".

## What was run
- No dev iteration. The configuration is Goal 18's, unchanged: RT-DETR R50
  at score threshold 0.6 (the best of 5 thresholds on DanceTrack train1,
  Goal 17), D10 attempt 1 (configs/d10_attempt01.json, light threshold
  0.5), LK at strides every, 4, 8, 12 and 16, D10 at stride 12. All phases
  of every stride.
- Data: 40 MOTSynth videos, the first 40 of a seeded sample (seed 20261218)
  of the 764 sequences, 0 skipped; the first 900 frames of each (20 fps,
  1920×1080; research/designs/2026-12-18-d26-motsynth-replication.md),
  36,000 frames (data_manifest/README.md, section "MOTSynth (Goal 20,
  D26)"). GT: MOTSynth pedestrians on frames 1..900, boxes not
  clipped to the image, visibility not filtered. Every frame scored with
  TrackEval (MOT17 preprocessing).
- Alignment check before the gate data, on two videos outside the sample
  (ms106, ms174): RT-DETR boxes matched the GT best at frame offset 0 on
  both (data_manifest/README.md).
- Both detector caches built twice and compared (MATCH on all 40 videos
  for each, maximum box and score difference 0.0); every arm ran twice
  with identical CSVs (research/diagnostics/d26_ab_record.txt). The run
  stopped once on a known non-deterministic host error and was resumed
  (research/process-log.md, 2026-12-18/19). One run.
- Gates committed (792f2f0) after the video manifests and before any cache
  or run on the 40 videos; each value recomputed by a blind agent from the
  gate's metric text and the raw files, agreeing to the last digit.

## Gate results

| Gate | Quantity (per video, over 40 videos) | Value | Bar | Verdict |
|---|---|---|---|---|
| G-0059 | HOTA, D10 stride 12 − LK stride 8, paired bootstrap 95% CI lower bound | 0.12065203203758292 | > −1 | passed |
| G-0060 | IDSW, D10 stride 12 − LK stride 8, mean | -17.715625 | ≤ 0 | passed |
| G-0061 | HOTA, LK stride 8 − LK stride 12, paired bootstrap 95% CI lower bound | 1.1746081622904796 | > 0 | passed |

The on_pass of all three gates applies: D26 is reported within its scope.

## Other metrics (not gated)
From `.venv/bin/python research/diagnostics/d26_reported.py` (seed
20261218; output in research/diagnostics/d26_reported_output.txt):

| D10 stride 12 − LK stride 8 | Mean [95% CI] | Videos negative |
|---|---|---|
| HOTA | +0.736 [0.121, 1.468] (median +0.382) | 16 of 40 |
| DetA | −0.161 [−0.570, 0.303] | 28 of 40 |
| AssA | +1.370 [0.466, 2.573] | 9 of 40 |
| MOTA | −0.805 [−1.366, −0.133] | 32 of 40 |
| IDF1 | +0.330 [−0.157, 0.897] | 24 of 40 |
| IDSW per video | −17.716 [−24.490, −12.184] | 34 of 40 |

- Mean HOTA: LK every frame 25.64, stride 4 23.11, stride 8 20.61,
  stride 12 19.23, stride 16 17.93; D10 stride 12 21.34. Per-video HOTA of
  LK every frame ranges from 9.6 to 57.2 (median 24.4).
- IDSW per video of LK falls as the stride grows (every frame 257.60,
  stride 4 194.11, stride 8 188.12, stride 12 183.87, stride 16 181.56)
  while HOTA falls.
- Equal expensive calls (D10 stride 12 − LK stride 12): HOTA +2.114, CI
  [1.346, 3.012], negative on 4 of 40.
- Expensive calls per video and phase: LK stride 8 113.38, LK stride 12
  and D10 stride 12 75.92. D10 ran its light detector on 395,560 of
  432,000 video-phase frames (91.6%).

## What the result does and does not show (results critique)
- D10 at stride 12 is within 1 HOTA point of LK at stride 8 on these 40
  MOTSynth videos (CI lower bound +0.12, which excludes −1). That D10 is
  better than LK at stride 8 rests on a lower bound just above 0, and the
  per-video differences are skewed (mean +0.736, median +0.382). They are
  larger on videos where LK at every frame scores higher (correlation 0.42;
  mean +0.21 on the 20 lower videos, +1.26 on the 20 higher), but not
  related to LK at stride 8's own HOTA (correlation −0.03).
- Across the external datasets tested with this bar, it passed on 1 of 2:
  on MOTSynth, which is synthetic, and not on the real PersonPath22
  videos (Goal 18, G-0053; Goal 19, G-0056 and G-0057). RT-DETR at 0.6 was
  the best of 5 thresholds on DanceTrack train1; the D10 light threshold
  stayed 0.5. The three gates carry no multiplicity correction.
- Calls, not compute: D10 at stride 12 makes fewer expensive (RT-DETR)
  calls than LK at stride 8 (0.67×) but runs its light detector on 91.6%
  of frames; no timing was compared.
- D10 makes fewer counted identity switches and has higher AssA than LK at
  stride 8. This is not better tracking overall: MOTA is lower and IDF1 is
  not separable from 0. Counted switches also fall in LK as detection
  falls with the stride.
- Unlike PersonPath22, on MOTSynth the light carrier adds HOTA at equal
  RT-DETR calls. Domain, frame rate, every-frame scoring and the GT
  convention all differ between the two datasets at once, so any
  explanation of the contrast is a hypothesis.

## Scope
RT-DETR R50 at threshold 0.6, D10 attempt 1 (light threshold 0.5), 40
MOTSynth videos, first 900 frames each, every frame scored against
unclipped GT without a visibility filter, one run, three gates without
multiplicity correction. Not covered: real video, other detectors or
thresholds, other D10 settings, the rest of each clip, compute or time.
G-0061 covers only the step from stride 8 to stride 12.
