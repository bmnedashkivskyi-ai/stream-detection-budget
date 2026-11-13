# Outcome: D11 (Goal 07, direction 2), re-acquiring light-detector carrier at fixed stride 12 on SportsMOT

Date: 2026-11-13 · Status: closed negative on the dev pin rule (Ledger
`Direction-closed` 2026-11-13 "D11 (Goal 07, direction 2): negative on the
dev pin rule"; owner Ruling "Owner closes D11 after attempt 2 of 10")

## What was run
Two of the ten allowed attempts, one change at a time, on all 45 SportsMOT
train sequences, with the torchvision Faster R-CNN R50-FPN v2 detector (COCO
person) on a fixed stride of 12 (12-phase mean). Between calls the D10 light
carrier (MobileNetV3-Large-FPN boxes, Hungarian snap at IoU 0.5, ambiguity
veto at 0.3) moved the boxes, with two additions
(`sdb/track.py` `reacquire_step`):
- a consistency check that undoes a snap when the light box differs from the
  track's LK-moved box in area by more than consist_scale² or in aspect ratio
  by more than consist_scale (consist_scale 1.3);
- re-acquisition: a track with no Hungarian pair takes a light box at IoU ≥
  reacq_iou (0.1) when that box is its only consistent candidate, is not
  Hungarian-paired, and overlaps no other track at reacq_iou.

Each attempt was computed twice and accepted only when its CSV and tracker
files were byte-identical. LK stride 8 (8-phase mean) and LK stride 12
(12-phase mean) come from `results/d10_dev_base.csv`, and D10 from
`results/d10_dev_attempt01.csv`. No D11 run was made on SportsMOT val, and
G-0020, G-0021 and G-0022 have no result.

## Dev pin results (exploratory, 45 train sequences, not gate evidence)
From `python -m sdb.gate_stats proxy-d11 results/d10_dev_base.csv
results/d11_dev_attemptNN.csv`. Each per-sequence difference is the D11
stride-12 mean minus the LK stride-8 mean. The pin rule needs all five:
bootstrap, t and leave-one-out lower bounds of the HOTA difference > −1,
mean IDSW difference ≤ 0, mean MOTA difference ≥ +1.

| Attempt | Change | HOTA boot lower | HOTA t lower | HOTA LOO min lower | IDSW mean diff | MOTA mean diff | pin_ok |
|---|---|---|---|---|---|---|---|
| 01 | as designed (light_score 0.5) | an exploratory −0.71 | an exploratory −0.73 | an exploratory −0.76 | an exploratory −3.84 | an exploratory −5.09 | False |
| 02 | 01 with light_score 0.3 | an exploratory −0.75 | an exploratory −0.77 | an exploratory −0.81 | an exploratory −3.95 | an exploratory −5.12 | False |

Both attempts failed only the MOTA condition. In each attempt, the MOTA
difference against LK stride 8 was negative on all 45 sequences (exploratory;
`research/diagnostics/d11_attempt0[12]_diag_output.txt`).

## Against D10 (exploratory, same 45 sequences)
Means of the per-sequence phase means (`research/diagnostics/d11_attempt_diag.py`):

| Arm | HOTA | DetA | MOTA | IDSW |
|---|---|---|---|---|
| LK stride 8 | an exploratory 25.87 | an exploratory 21.80 | an exploratory −243.14 | an exploratory 78.67 |
| D10 attempt 01 | an exploratory 25.51 | an exploratory 21.34 | an exploratory −248.36 | an exploratory 74.56 |
| D11 attempt 01 | an exploratory 25.44 | an exploratory 21.26 | an exploratory −248.24 | an exploratory 74.84 |
| D11 attempt 02 | an exploratory 25.39 | an exploratory 21.26 | an exploratory −248.27 | an exploratory 74.73 |

The paired mean MOTA difference against D10 was an exploratory +0.13
(attempt 01) and an exploratory +0.10 (attempt 02); the paired mean HOTA
difference against D10 was an exploratory −0.07 and an exploratory −0.11.

## How often the new steps acted (exploratory, counts over 540 jobs per attempt)
- Attempt 01: the consistency check undid an exploratory 449,836 of an exploratory 4,319,153 non-vetoed
  Hungarian pairs (an exploratory 0.104), and an exploratory 16,411 re-acquisitions fired.
- Attempt 02: the check undid an exploratory 585,775 of an exploratory 5,195,238 non-vetoed pairs (an
  exploratory 0.113), and an exploratory 39,487 re-acquisitions fired.
- Why re-acquisition rarely fired (attempt 01 config, 9 of 45 sequences,
  phase 0, no GT; `research/diagnostics/d11_reacq_reasons_output.txt`): for an
  exploratory 0.831 of the track-frames that could re-acquire, no light box
  with score ≥ 0.5 had IoU ≥ 0.1 with the track at all; for an exploratory
  0.111 only boxes already Hungarian-paired with other tracks did; an
  exploratory 0.001 were re-acquired. With reacq_iou 0.3 the first share was
  an exploratory 0.926. Which of these track-frames were tracks off their own
  person (GT) was not measured.

## What this does not show
Whether this carrier meets G-0020, G-0021 and G-0022 on SportsMOT val: val
was not run. Anything about settings not tried (other consist_scale or
reacq_iou values with light_score 0.3, other re-acquisition pools or
uniqueness rules), other light detectors, other strides, detectors or
benchmarks.

## Next
Goal 07 has reached K = 2 (D10 closed positive within its scope, D11 closed
negative). A Concept-review comes next; nothing opens or runs before the
owner's choice.
