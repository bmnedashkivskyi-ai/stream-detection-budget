# Outcome: D12 (Goal 08, direction 1), LK with a confidence-gated detector-box velocity at fixed stride 12 on SportsMOT

Date: 2026-11-16 · Status: closed negative on the dev pin rule (Ledger
`Direction-closed` 2026-11-16 "D12 (Goal 08, direction 1): negative on the
dev pin rule"; owner Ruling "Owner closes D12 after attempt 1 of 10")

## What was run
One of the ten allowed attempts, on all 45 SportsMOT train sequences, with
the torchvision Faster R-CNN R50-FPN v2 detector (COCO person) on a fixed
stride of 12 (12-phase mean). Between calls the LK tracker of `sdb/track.py`
moved the boxes, with one change (carrier "lkv", `velocity_step`): on a step
where LK kept fewer than vel_conf = 0.75 of its grid points, and the track had
a velocity from its last two matched detector boxes at least 12 frames apart,
the box centre moved by 0.5 × that velocity + 0.5 × the LK displacement, with
the LK box's size.

The attempt was computed twice and accepted only when its CSV and tracker
files were byte-identical. LK stride 8 (8-phase mean) and LK stride 12
(12-phase mean) come from `results/d10_dev_base.csv`. No D12 run was made on
SportsMOT val, and G-0023, G-0024 and G-0025 have no result.

## Dev pin result (exploratory, 45 train sequences, not gate evidence)
From `python -m sdb.gate_stats proxy-d11 results/d10_dev_base.csv
results/d12_dev_attempt01.csv`. Each per-sequence difference is the D12
stride-12 mean minus the LK stride-8 mean. The pin rule needs all five:
bootstrap, t and leave-one-out lower bounds of the HOTA difference > −1,
mean IDSW difference ≤ 0, mean MOTA difference ≥ +1.

| Attempt | Change | HOTA boot lower | HOTA t lower | HOTA LOO min lower | IDSW mean diff | MOTA mean diff | pin_ok |
|---|---|---|---|---|---|---|---|
| 01 | as designed (vel_conf 0.75, vel_weight 0.5) | an exploratory −1.87 | an exploratory −1.87 | an exploratory −1.89 | an exploratory +4.55 | an exploratory −6.16 | False |

All five conditions failed.

## Against LK stride 12 (exploratory, same 45 sequences)
Means of the per-sequence phase means (`research/diagnostics/d12_attempt_diag.py`,
output `research/diagnostics/d12_attempt01_diag_output.txt`):

| Arm | HOTA | DetA | AssA | MOTA | IDSW |
|---|---|---|---|---|---|
| LK stride 8 | an exploratory 25.87 | an exploratory 21.80 | an exploratory 32.83 | an exploratory −243.14 | an exploratory 78.67 |
| LK stride 12 | an exploratory 24.45 | an exploratory 20.83 | an exploratory 30.74 | an exploratory −248.93 | an exploratory 81.27 |
| D12 attempt 01 | an exploratory 24.22 | an exploratory 20.79 | an exploratory 30.21 | an exploratory −249.30 | an exploratory 83.23 |

Against LK stride 12, the carrier it modifies, the paired mean differences
were HOTA an exploratory −0.23 (higher on 18 of 45 sequences), MOTA an
exploratory −0.38 (higher on 10 of 45) and IDSW an exploratory +1.96 (fewer
on 7 of 45).

## How often the velocity acted (exploratory, counts over 540 jobs)
The velocity was blended in on an exploratory 2,379,045 of 21,447,437
carried track steps (an exploratory 0.111; misses included), with
per-sequence quartiles of an exploratory 0.068, 0.084 and 0.109.

## Grounding behind the design (exploratory, existing LK, no D12 code)
`research/diagnostics/d12_lk_gain_consistency_output.txt`: with GT boxes
carried by LK over 12-frame intervals on the same 45 sequences, on intervals
where the GT centre moved at least 0.15 of the box side, LK's median
projection gain on the GT centre motion was an exploratory 0.962; the
projection gain on moved intervals was not stable per person (ICC(1) an
exploratory 0.058, over ids with at least 3 moved intervals); among moved
intervals, those whose lowest LK confidence was below 0.75 had a projection
gain below 0.5 in an exploratory 24.9–33.1% of cases (three confidence bins),
against an exploratory 3.2% at confidence ≥ 0.9.

## What this does not show
Which blended steps helped and which hurt (a per-step GT analysis was not
run), whether this carrier meets G-0023, G-0024 and G-0025 on SportsMOT val
(val was not run), and anything about settings not tried (other vel_conf or
vel_weight values), other velocity sources, other detectors, strides or
benchmarks.

## Next
Goal 08 has one direction left (K = 2; one negative so far, M = 3). The next
Design Note names D12 as a negative it is designed around; nothing opens
before the owner's choice of direction.
