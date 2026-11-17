# Outcome: D13 (Goal 08, direction 2), LK with background-motion masking at fixed stride 12 on SportsMOT

Date: 2026-11-17 · Status: closed negative on the dev pin rule (Ledger
`Direction-closed` 2026-11-17 "D13 (Goal 08, direction 2): negative on the
dev pin rule"; owner Ruling "Owner closes D13 after attempt 2 of 10")

## What was run
Two of the ten allowed attempts, on all 45 SportsMOT train sequences, with
the torchvision Faster R-CNN R50-FPN v2 detector (COCO person) on a fixed
stride of 12 (12-phase mean). Between calls the LK tracker of `sdb/track.py`
moved the boxes, with one change (carrier "lkb"): on each frame the
background motion was the median forward-backward-checked LK displacement of
a 24 × 14 frame grid outside all track boxes (none if fewer than 8 points
were kept); in each track's LK step, kept grid points whose displacement was
within bg_tol of the background motion were dropped, and the box moved by
the median of the remaining points when at least max(4, fg_min × kept) of
them remained; otherwise the plain LK step was used.

Each attempt was computed twice and accepted only when its CSV and tracker
files were byte-identical. LK stride 8 (8-phase mean) and LK stride 12
(12-phase mean) come from `results/d10_dev_base.csv`. No D13 run was made on
SportsMOT val, and G-0026, G-0027 and G-0028 have no result.

## Dev pin result (exploratory, 45 train sequences, not gate evidence)
From `python -m sdb.gate_stats proxy-d11 results/d10_dev_base.csv
results/d13_dev_attemptNN.csv`. Each per-sequence difference is the D13
stride-12 mean minus the LK stride-8 mean. The pin rule needs all five:
bootstrap, t and leave-one-out lower bounds of the HOTA difference > −1,
mean IDSW difference ≤ 0, mean MOTA difference ≥ +1.

| Attempt | Change | HOTA boot lower | HOTA t lower | HOTA LOO min lower | IDSW mean diff | MOTA mean diff | pin_ok |
|---|---|---|---|---|---|---|---|
| 01 | as designed (bg_tol 1.0, fg_min 0.25) | an exploratory −1.03 | an exploratory −1.04 | an exploratory −1.06 | an exploratory −11.15 | an exploratory −3.46 | False |
| 02 | bg_tol 0.5 | an exploratory −1.14 | an exploratory −1.15 | an exploratory −1.17 | an exploratory −8.30 | an exploratory −3.82 | False |

In both attempts the IDSW condition held and the three HOTA conditions and
the MOTA condition failed.

## Against LK stride 8 and LK stride 12 (exploratory, same 45 sequences)
Means of the per-sequence phase means (`research/diagnostics/d13_attempt_diag.py`,
outputs `research/diagnostics/d13_attempt01_diag_output.txt` and
`research/diagnostics/d13_attempt02_diag_output.txt`):

| Arm | HOTA | DetA | AssA | MOTA | IDSW |
|---|---|---|---|---|---|
| LK stride 8 | an exploratory 25.87 | an exploratory 21.80 | an exploratory 32.83 | an exploratory −243.14 | an exploratory 78.67 |
| LK stride 12 | an exploratory 24.45 | an exploratory 20.83 | an exploratory 30.74 | an exploratory −248.93 | an exploratory 81.27 |
| D13 attempt 01 | an exploratory 25.11 | an exploratory 20.91 | an exploratory 32.21 | an exploratory −246.61 | an exploratory 67.52 |
| D13 attempt 02 | an exploratory 24.94 | an exploratory 20.89 | an exploratory 31.84 | an exploratory −246.97 | an exploratory 70.38 |

Against LK stride 12, the carrier it modifies, attempt 01's paired mean
differences were HOTA an exploratory +0.66 (higher on 32 of 45 sequences),
MOTA an exploratory +2.32 (higher on 27 of 45) and IDSW an exploratory
−13.75 (fewer on 31 of 45); attempt 02's were HOTA an exploratory +0.49
(higher on 37 of 45), MOTA an exploratory +1.96 (higher on 37 of 45) and
IDSW an exploratory −10.89 (fewer on 40 of 45).

Against LK stride 8, attempt 01's DetA was lower on all 45 sequences (mean
difference an exploratory −0.90) and its MOTA higher on 2 of 45 (an
exploratory −3.46); its IDSW was lower on 37 of 45 (an exploratory −11.15).

## How often the mask acted (exploratory, counts over 540 jobs per attempt)
Masked steps (the box moved by the foreground median) were an exploratory
0.275 of carried track steps in attempt 01 (misses included; per-sequence
quartiles an exploratory 0.198, 0.270 and 0.319) and an exploratory 0.427 in
attempt 02. Steps that dropped at least one background point were an
exploratory 0.199 in attempt 01 and an exploratory 0.262 in attempt 02.

## Grounding behind the design (exploratory, existing LK, no D13 code)
`research/diagnostics/goal08_mota_decomp_output.txt`: on the same 45
sequences, LK stride 12 against LK stride 8 had an exploratory +8,988.9 FN
and an exploratory +9,050.5 FP (summed per-sequence phase means) and an
exploratory +116.8 IDSW. `research/diagnostics/goal08_lk_background_pull_output.txt`:
with GT boxes carried by LK over 12-frame intervals on the 45 train
sequences, among intervals where the GT centre moved at least 0.15 of the
box side and LK's projection gain on the GT centre motion was below 0.5,
LK's motion was closer to the background motion (median LK motion of a
24 × 14 grid outside the GT boxes) than to the GT motion in an exploratory
67.9% of 2,663 intervals.

## What this does not show
Why the mask recovered only part of the MOTA gap (a per-step GT analysis of
masked steps was not run), whether this carrier meets G-0026, G-0027 and
G-0028 on SportsMOT val (val was not run), and anything about settings not
tried (bg_tol above 1.0, other fg_min values), other masking rules, other
detectors, strides or benchmarks.

## Next
D13 is Goal 08's second direction (K = 2), and both closed negative on the
dev pin rule. A Concept-review of Goal 08 follows; nothing opens before the
owner's choice.
