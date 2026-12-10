# Outcome: D24 (Goal 18, direction 1), the Goal 17 configuration on 40 PersonPath22 videos: D10 at stride 12 vs LK at stride 8 and the LK stride 8 → 12 step

Date: 2026-12-10 · Status: closed negative (G-0053 failed; G-0054 and
G-0055 passed, a partial pass); results critique blocking (claims), decided
by Ruling 2026-12-10 "D24 claims: accept the critic's conditions".

## What was run
- Configuration from Goal 17, not tuned on PersonPath22 (no dev
  iteration): RT-DETR R50 (PekingU/rtdetr_r50vd, COCO-only weights) at score
  threshold 0.6, pinned on DanceTrack train1 as the best of 5 thresholds;
  D10 (configs/d10_attempt01.json, unchanged, with the unchanged
  MobileNetV3-Large-FPN light detector) at stride 12; LK at every frame and
  strides 4, 8, 12, 16. All phases of every stride.
- Gate data: 40 PersonPath22 videos, its first use in this project, drawn by
  a seeded sample (seed 20261209) from 173 eligible videos with 0 skips,
  30,258 frames at the native frame rate (24 to 30 fps). Tracking ran on
  every frame; HOTA (TrackEval, MOT17 preprocessing) was scored only on the
  annotated key frames, against the amodal boxes (data_manifest/README.md,
  section "PersonPath22").
- Both detector caches were built twice and compared (MATCH on all 40
  videos for each, max box and score difference 0.0); both tracker arms ran
  twice with byte-identical CSVs. One run.
- Gates committed (e69fdab) before any cache or run on PersonPath22; each
  value recomputed by a blind agent from the gate's metric text and the raw
  files, agreeing to the last digit.

## Gate results

| Gate | Quantity (per video, paired bootstrap 95% CI over 40 videos) | Value | Bar | Verdict |
|---|---|---|---|---|
| G-0053 | HOTA, D10 stride 12 − LK stride 8, CI lower bound | -1.2890883621317648 | > −1 | failed |
| G-0054 | IDSW, D10 stride 12 − LK stride 8, mean | -3.693749999999999 | ≤ 0 | passed |
| G-0055 | HOTA, LK stride 8 − LK stride 12, CI lower bound | 0.6342555687073314 | > 0 | passed |

G-0053's on_fail applies: D24 closes negative. G-0054 and G-0055 are a
partial pass and are reported only as such.

## Other metrics from the gate run (not gated)
From `.venv/bin/python research/diagnostics/d24_reported.py` (seed
20261209; output in research/diagnostics/d24_reported_output.txt):

| D10 stride 12 − LK stride 8 | Mean | 95% CI |
|---|---|---|
| HOTA | −0.846 | [−1.289, −0.341] |
| DetA | −1.223 | [−1.523, −0.947] |
| AssA | −0.530 | [−1.275, 0.395] |
| MOTA | −1.451 | [−1.884, −1.014] |
| IDF1 | −0.312 | [−0.746, 0.220] |
| IDSW per video | −3.694 | [−5.269, −2.275] |

D10 stride 12 was below LK stride 8 in HOTA on 32 of the 40 videos (median
−1.063).

At equal expensive calls (D10 stride 12 − LK stride 12): HOTA +0.034, CI
[−0.553, 0.688]; DetA −0.328, CI [−0.690, 0.055]; AssA +0.356, CI
[−0.645, 1.484]; IDSW −2.196, CI [−4.310, −0.315].

LK stride curve on PersonPath22 (mean HOTA; expensive calls per video):
every frame 33.18 (756.45), stride 4 33.20 (189.86), stride 8 32.02
(95.43), stride 12 31.14 (63.95), stride 16 30.35 (48.22); D10 stride 12
31.18 (63.95). Only the stride 8 → 12 step is gated (G-0055): LK stride 8
− stride 12 HOTA +0.880, CI [0.634, 1.138], positive on 37 of 40 videos;
on DanceTrack train2 (D23) the same step was +2.121, CI [1.382, 2.980].

## What the result does and does not show (results critique)
- Non-inferiority within 1 HOTA point of D10 at stride 12 to LK at stride 8
  is not shown on these 40 videos, and D10 at stride 12 is worse than LK at
  stride 8 (the CI excludes 0). The mean difference (−0.846) lies inside
  the 1-point margin, so the result does not show that D10 is worse by more
  than 1 point.
- G-0054: fewer counted identity switches, not better association. D10 also
  had lower DetA and MOTA (CIs below 0), which fits missed or spurious
  detections but was not decomposed, and its AssA and IDF1 differences are
  not separable from 0.
- At equal expensive calls the light carrier added no detectable HOTA over
  LK on PersonPath22.
- Calls, not compute: D10 at stride 12 makes the same number of expensive
  RT-DETR calls as LK at stride 12, a third fewer than LK at stride 8, but
  runs its light detector on 332,398 of 363,096 video-phase frames (91.5%).
  No timing was compared.
- Threshold: best of 5 on DanceTrack train1, only at 0.6; neither it nor
  the light detector's threshold was checked on PersonPath22.
- Cause: the difference from DanceTrack cannot be attributed. The data
  domain, the light detector's threshold, key-frame scoring and the amodal
  boxes all changed at once; any of them as the cause is a hypothesis.
- Goal 17's result is not replicated on PersonPath22.

## Scope
RT-DETR R50 at threshold 0.6, D10's configuration and light detector
unchanged, 40 PersonPath22 videos at 24 to 30 fps scored on key frames
against amodal boxes, strides 12 and 8 for the D10 comparison and 8 and 12
for the curve gate, one run. Not covered: other detectors or thresholds,
per-frame scoring, visible-box ground truth, other PersonPath22 videos, the
rest of the stride curve as a gated claim, compute or time.
