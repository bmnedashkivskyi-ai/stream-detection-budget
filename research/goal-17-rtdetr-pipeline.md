# Goal Note: Goal 17: the stride curve and D10 at stride 12 vs LK at stride 8 with an RT-DETR detector

Date: 2026-12-08 · Status: closed positive within the tested scope, 2026-12-09 (D23: G-0050, G-0051, G-0052 passed on DanceTrack train2, second gate use, RT-DETR R50 at threshold 0.6 pinned as best of 5 on train1, one run; outcome note research/designs/2026-12-08-d23-rtdetr-pipeline.outcome.md)

Commit this note and record a `Goal-opened` Ledger entry before the
first direction under it (spec §4.6, ADR-0006). The numbers below are
fixed at commit time; changing them is a human Ruling in the Ledger.

## Question
With a stronger expensive detector at a reasonable operating point
(RT-DETR R50, PekingU/rtdetr_r50vd, COCO-only weights, person class,
score threshold pinned on dev), does the LK stride curve keep its shape
(fewer calls still cost HOTA between stride 8 and stride 12), and does the
D10 light carrier (configs/d10_attempt01.json, unchanged, with the
unchanged MobileNetV3 light detector) at stride 12 still hold HOTA within
one point of LK at stride 8, on DanceTrack train2?

## What counts as an answer
Gates committed after the pin Ruling and before any train2 RT-DETR data is
produced (ADR-0029), on DanceTrack train2 (20 sequences), per sequence,
paired bootstrap 95% CI over sequences, 10,000 resamples, fixed seed:
- Non-inferiority (as G-0047): lower bound of the CI of 12-phase-mean
  D10 stride 12 − 8-phase-mean LK stride 8 HOTA > −1.
- Identity (as G-0048): mean of the same difference in IDSW ≤ 0.
- Stride curve: lower bound of the CI of 8-phase-mean LK stride 8 −
  12-phase-mean LK stride 12 HOTA > 0.
- Positive: all three pass. Negative within scope: any fails. LK every
  frame, stride 4 and stride 16, DetA, AssA, MOTA and calls are reported,
  not gated.

## Data
- Dev (pin only): the 20 DanceTrack train1 sequences.
- Gate: DanceTrack train2, second gate use (Goal 14 gated the same
  comparison there on the Faster R-CNN detector and passed; Goal 15 timed
  its frames). No RT-DETR arm has run on any split.

## Prior evidence
- On the Faster R-CNN detector, D10 at stride 12 vs LK at stride 8 passed
  its non-inferiority and identity gates on SportsMOT val (G-0018,
  G-0019) and on DanceTrack train2 (G-0047, G-0048), and LK stride 8 −
  stride 12 on DanceTrack val was 30.72 − 29.42 HOTA (paper/table_levels.csv,
  gate data of earlier Goals).
- RT-DETR R50 reports 53.1 AP on COCO val2017 (model card); no run of it
  exists in this project.

## Stop rules
- Max directions K: 1
- Concept review every M consecutive negative directions: 3
- Resource budget: 3 GPU-hours; calendar time to 2026-12-12. Past either
  with runs unfinished, nothing more runs until the owner's Ruling.

At each concept review the human chooses: continue (the next direction
names which negatives it is designed around), revise the concept (close
this Goal, open a new one), or refuted (close this Goal as negative
within the tested scope).

## Directions
<Appended as they open. Each line: date · Design Note path · outcome.>
- 2026-12-08 · research/designs/2026-12-08-d23-rtdetr-pipeline.md · positive within the tested scope: G-0050 (HOTA CI lower of D10 stride 12 − LK stride 8) 1.475651192171342 > −1, G-0051 (mean IDSW difference) −12.002083333333335 ≤ 0, G-0052 (HOTA CI lower of LK stride 8 − LK stride 12) 1.3821916115905037 > 0; threshold 0.6 best of 5 on train1; fewer expensive calls, not less compute (D10's light detector runs on 91.6% of sequence-phase frames); a weak replication of Goal 14 on the same sequences (r = 0.835), not a stronger-detector gain at these strides; outcome research/designs/2026-12-08-d23-rtdetr-pipeline.outcome.md
