# Outcome: D17 (Goal 11, direction 2), one OpenCV NanoTrack per track with an ambiguity fallback to LK, at fixed stride 12, gated on MOT17 train

Date: 2026-11-30 · Status: G-0038, G-0039 and G-0040 passed; results critique
blocking (claims), owner Ruling 2026-11-30 "D17 results critique: claims only
with the critic's conditions". Every claim below carries those conditions.

## What was run
- Expensive detector: torchvision Faster R-CNN R50-FPN v2 (COCO person), on a
  fixed stride of 12, all 12 phases, the same calls for both arms.
- Carrier "sotg" of `sdb/track.py`: carrier "sot" (one OpenCV tracker per
  track, re-initialised at every call), plus one pass per frame: a track whose
  updated box overlaps another track's updated box at IoU ≥ amb_iou takes the
  plain LK step from its previous box, and its tracker is re-initialised there.
- Configuration configs/d17_attempt01.json (NanoTrack, min_score 0.0, amb_iou
  0.3), pinned on SportsMOT train (Ledger Ruling 2026-11-30 "D17:
  configs/d17_attempt01.json pinned for G-0038, G-0039 and G-0040").
- Comparison: the D10 light-detector carrier (configs/d10_attempt01.json).
  The two arms differ in more than the tracker: D10 snaps boxes to a light
  detector, "sotg" uses none, so no single part is credited with a difference.
- Gate data: MOT17 train, 7 videos (MOT17-02, -04, -05, -09, -10, -11, -13),
  first use; no sequence shared with the dev data. Each arm was computed twice
  and accepted only when its CSV and tracker files were byte-identical
  (results/d17_mot17_sotg.csv, results/d17_mot17_d10.csv @ 59eb9ab).

## How many configurations were tried
On MOT17 this is best of 1: only the pinned configuration was run. On dev
(45 SportsMOT train sequences) it is the first of up to 3 D17 attempts, and
the 4th configuration of Goal 11 on those sequences, after 3 D16
configurations; D17 was designed from diagnostics of D16 on the same
sequences.

## Gate results (MOT17 train; per sequence, 12-phase mean of sotg − 12-phase mean of D10; mean over the 7 videos)

| Gate | Metric | Value | Bar | Verdict |
|---|---|---|---|---|
| G-0038 | HOTA | 0.5449623670397291 | > 0 | passed |
| G-0039 | MOTA | 0.3164117263035151 | > 0 | passed |
| G-0040 | IDSW | −5.33333333333333 | ≤ 0 | passed |

Blind recomputes agree (research/gates/G-0038.toml, G-0039.toml,
G-0040.toml `[result]`).

## The margins lie inside the noise
From `.venv/bin/python research/diagnostics/G-0038_G-0040_critique.py
results/d17_mot17_sotg.csv results/d17_mot17_d10.csv` (the critic's script),
output research/diagnostics/G-0038_G-0040_critique_output.txt; paired
bootstrap over the 7 videos, seed 20261125. Per-sequence differences in the
order MOT17-02, -04, -05, -09, -10, -11, -13.

| Metric | Per-sequence differences | sotg better on | 95% CI of the mean |
|---|---|---|---|
| HOTA | −0.22, +0.52, −1.47, −1.54, +3.57, −0.71, +3.66 | 3 of 7 | [−0.906, +2.137] |
| MOTA | −0.93, −1.33, −0.91, −1.63, +3.49, +0.17, +3.35 | 3 of 7 | [−1.087, +1.894] |
| IDSW | −3.08, −2.67, +2.00, +6.83, −14.58, +0.08, −25.92 | 4 of 7 (more switches on 3 of 7) | [−13.750, +1.440] |

- All three CIs include 0. No difference between the carriers is shown at
  this sample size.
- The means rest on MOT17-10 and MOT17-13. Leaving out either one makes the
  MOTA mean negative (lowest leave-one-out mean −0.2122).
- Not gated, same source: the AssA mean is higher (+1.2048, CI [−0.992,
  +3.719]) and the DetA mean is lower (−0.2047, CI [−0.826, +0.422], lower in
  all 12 phase means); both CIs include 0.

## Dev numbers (exploratory, 45 SportsMOT train sequences, not gate evidence)
`python -m sdb.gate_stats proxy-d16 results/d15_dev_d10.csv
results/d17_dev_attempt01.csv`: an exploratory HOTA CI lower bound +0.769,
an exploratory mean MOTA difference +4.26, an exploratory mean IDSW
difference −10.15 (pin_ok True). The differences on MOT17 are smaller; the
dev numbers do not support the MOT17 result.

## Timing (exploratory, not a tested quantity, not a cost ratio)
Frame-weighted mean `flow_ms` (`flow_ms_mean` in the `.timing.json` files,
4 workers in both arms). For D10 it is the LK step only: the light
detector's inference (read from a cache) and the snap are not timed. For
"sotg" it is the tracker updates, the re-inits and the LK fallback, without
the inits on call frames. An exploratory 318.58 ms for "sotg" against an
exploratory 42.59 ms for D10 on MOT17, and an exploratory 531.48 ms against
an exploratory 70.06 ms on dev. Because the two arms' timed work differs,
the ratio of these numbers is not a ratio of carrier costs, and no cost
comparison is made (owner Ruling 2026-11-30 "Final review: timing is not a
cost ratio").

## What this licenses
On MOT17 train (7 videos, first use), with this detector at a fixed stride
of 12, the "sotg" carrier (one OpenCV NanoTrack per track that falls back to
the LK step when tracks overlap; configuration pinned on SportsMOT train as
the first of up to 3 D17 attempts and the 4th configuration of Goal 11 on
dev) passed the three committed gates against the D10 carrier: mean HOTA
difference > 0, mean MOTA difference > 0, mean IDSW difference ≤ 0. Each
margin lies inside a bootstrap 95% CI that includes 0, with "sotg" better on
3 of 7 videos for HOTA and MOTA and more identity switches than D10 on 3 of 7, and the means rest on
MOT17-10 and MOT17-13.

Not licensed:
- that "sotg" is better than D10 on MOT17 or in general: no difference is
  shown at 7 videos;
- which part causes a difference (tracker, fallback, or the absence of the
  light-detector snap);
- that the learned tracker carries boxes better: DetA is lower;
- call savings, other strides, detectors or datasets;
- anything about compute beyond the exploratory timings above.
