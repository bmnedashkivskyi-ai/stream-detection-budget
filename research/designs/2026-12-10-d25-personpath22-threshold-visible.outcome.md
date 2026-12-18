# Outcome: D25 (Goal 19), D10's light threshold pinned on PersonPath22 dev videos and gated on 40 new videos against amodal and visible boxes

Date: 2026-12-18 · Status: closed negative (G-0056, G-0057 and G-0058
failed); results critique blocking (claims), decided by Ruling 2026-12-18
"D25 claims: accept the critic's conditions".

## What was run
- Dev (threshold pin only): 20 PersonPath22 videos at positions 40–59 of
  the D24 sample order (seed 20261209), none of D24's 40. D10 at stride 12
  with light_score 0.3, 0.4, 0.5, 0.6 and 0.7 (configs/d25_light03.json …
  d25_light07.json; 0.5 is configs/d10_attempt01.json), all other D10
  settings unchanged, RT-DETR R50 at 0.6. Pin rule fixed in the Design Note:
  the highest mean stride 12 key-frame HOTA (amodal boxes). Pin: 0.3, the
  best of 5 thresholds on 20 dev videos and the lowest value of the tested
  range (Ruling 2026-12-17 "D25 pin: D10 light threshold 0.3").
- Gate data: 40 new PersonPath22 videos (positions 63–103; one position
  skipped for a repeated id in its visible annotation), none of the dev 20
  or D24's 40 (data_manifest/README.md, section "PersonPath22 (Goal 19,
  D25; dev and gate sets)"). Tracking on every frame; HOTA (TrackEval, MOT17
  preprocessing) on the annotated key frames only, against the amodal boxes
  and, by rescoring the same tracker outputs (sdb.rescore), against the
  visible boxes kept on the same key frames.
- Arms: LK at strides 8 and 12, D10 at stride 12 with light threshold 0.3,
  and D10 at stride 12 with 0.5. All phases of every stride. Both detector
  caches built twice and compared (MATCH on all 40 videos for each, maximum
  box and score difference 0.0); every arm ran twice with identical CSVs,
  amodal and visible (research/diagnostics/d25_ab_record.txt: the
  compare_dets lines from the run logs and the sha256 of each A and B CSV).
  One run.
- Gates committed (6a823fd) after the pin and the gate-video manifest and
  before any cache or run on the 40 videos; each value recomputed by a blind
  agent from the gate's metric text and the raw files, agreeing to the last
  digit.

## Gate results

| Gate | Quantity (per video, paired bootstrap 95% CI over 40 videos) | Value | Bar | Verdict |
|---|---|---|---|---|
| G-0056 | HOTA, D10 stride 12 (0.3) − LK stride 8, amodal, CI lower bound | -1.5000756680514542 | > −1 | failed |
| G-0057 | the same against visible boxes, CI lower bound | -1.676553822783772 | > −1 | failed |
| G-0058 | HOTA, D10 stride 12 at 0.3 − at 0.5, amodal, CI lower bound | -0.03046571591371338 | > 0 | failed |

The on_fail of all three gates applies: D25 closes negative.

## Other metrics (not gated)
From `.venv/bin/python research/diagnostics/d25_reported.py` (seed
20261210; output in research/diagnostics/d25_reported_output.txt):

| D10 stride 12 (0.3) − LK stride 8 | Amodal: mean [95% CI] | Visible: mean [95% CI] |
|---|---|---|
| HOTA | −1.106 [−1.500, −0.707] | −1.189 [−1.677, −0.692] |
| DetA | −1.108 [−1.378, −0.851] | −1.462 [−1.808, −1.118] |
| AssA | −1.084 [−1.798, −0.381] | −0.770 [−1.556, 0.019] |
| MOTA | −1.085 [−1.393, −0.770] | −1.462 [−1.990, −0.982] |
| IDF1 | −0.514 [−0.857, −0.172] | −0.600 [−1.043, −0.168] |
| IDSW per video | −3.415 [−5.664, −1.484] | −4.433 [−6.513, −2.677] |

D10 at stride 12 was below LK at stride 8 in HOTA on 36 of the 40 videos
(amodal) and on 33 of 40 (visible).

- Threshold on the gate set: 0.3 − 0.5 HOTA +0.039, CI [−0.030, 0.106]
  (amodal), +0.050, CI [−0.020, 0.118] (visible); D10 at 0.5 − LK stride 8
  −1.145, CI [−1.557, −0.723] (amodal), against −1.106 at 0.3.
- Equal expensive calls (D10 stride 12 at 0.3 − LK stride 12): HOTA
  −0.386, CI [−0.806, 0.085] (amodal); −0.111, CI [−0.651, 0.479]
  (visible).
- Dev (20 videos, amodal; exploratory, used only for the pin): exploratory
  mean HOTA at 0.3 … 0.7 26.612, 26.583, 26.501, 26.471, 26.499; an
  exploratory 0.3 − 0.5 of +0.111, CI [−0.005, 0.228]; an exploratory D10
  at 0.3 − LK stride 8 of −1.196, CI [−1.661, −0.757].
- Expensive calls per video and phase: LK stride 8 85.67, LK stride 12 and
  D10 stride 12 57.44. D10 ran its light detector on 298,023 of 325,596
  video-phase frames (91.5%).

## What the result does and does not show (results critique)
- Non-inferiority within 1 HOTA point of D10 at stride 12 (light threshold
  0.3) to LK at stride 8 is not shown on these 40 videos, against amodal
  boxes or against visible boxes, and D10 at stride 12 is worse than LK at
  stride 8 (both CIs exclude 0). The result does not show that D10 is worse
  by more than 1 point.
- The pinned threshold 0.3 is not shown better than 0.5; any difference is
  at most about 0.1 HOTA on the gate set (CI upper bounds 0.106 amodal,
  0.118 visible). The result does not show that the threshold has
  no effect, nor that 0.3 is equal to or worse than 0.5.
- The pin is the best of 5 thresholds on 20 dev videos in the range
  0.3–0.7; thresholds below 0.3 were not tried.
- Calls, not compute: D10 at stride 12 makes fewer expensive (RT-DETR)
  calls than LK at stride 8 but runs its light detector on 91.5% of
  frames; no timing was compared. At equal calls the difference to LK at
  stride 12 is not separable from 0.
- The visible-box scoring rescores the same tracker outputs and is not
  independent evidence. The HOTA gap to LK at stride 8 against visible
  boxes (−1.189) is no smaller than against amodal boxes (−1.106), so this result does not support the idea that D10
  loses mainly on occluded people (descriptive only).
- Goal 19's question is answered only for these two setup changes: the
  light threshold within 0.3–0.7 and the box type, with the other D10
  settings unchanged. Within that scope, neither change removed the gap to
  LK at stride 8 seen in Goal 18. That the method itself fails on
  PersonPath22 is a hypothesis.

## Scope
RT-DETR R50 at threshold 0.6, D10 attempt 1 with only light_score varied
(0.3–0.7, pinned at 0.3), 40 new PersonPath22 videos scored on key frames
against amodal and visible boxes, one run, three gates without
multiplicity correction. Not covered: thresholds below 0.3, other D10
settings, other detectors or RT-DETR thresholds, per-frame scoring, other
datasets, compute or time.
