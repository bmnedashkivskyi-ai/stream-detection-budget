# Outcome: D8 (Goal 06, direction 1), RAFT-small dense-flow box carrier at fixed stride 12

Date: 2026-11-09 · Status: closed negative on the dev proxy (Ledger
`Direction-closed` 2026-11-09 "D8 (Goal 06, direction 1): negative on the
dev proxy"; owner Ruling "Owner closes D8 after attempt 3 of 10")

## What was run
Three of the ten allowed attempts, one change at a time, on all 20 DanceTrack
train1 sequences, with the torchvision Faster R-CNN R50-FPN v2 detector (COCO
person) on a fixed stride of 12 (12-phase mean). Between detector calls each
box was moved by torchvision RAFT-small optical flow (C_T_V2 weights, frames at
scale 0.5, 12 flow updates), cached once per sequence: the flow was sampled on
the LK tracker's 8 × 8 grid inside the box and the box moved by the median of
the samples. Matching, track birth and removal are those of the LK tracker in
`sdb/track.py`. The flow cache was computed twice (max |A − B| = 0.0 on every
sequence); each attempt was computed twice and accepted only when its CSV and
tracker files were byte-identical. LK stride 8 (8-phase mean) and LK stride 12
(12-phase mean) come from `results/d8_dev_base.csv` (computed twice, A == B).
No flow or run was made on DanceTrack val for D8, and G-0016 has no result.

## Dev proxy results (exploratory, 20 train1 sequences, not gate evidence)
From `python -m sdb.gate_stats proxy-d8 results/d8_dev_base.csv
results/d8_dev_attemptNN.csv`: per sequence, mean RAFT stride-12 HOTA minus
mean LK stride-8 HOTA; bar: lower bound of the 95% paired bootstrap CI
(seed 20261107) > −1.

| Attempt | Change | Mean RAFT s12 HOTA | Mean difference | CI lower bound |
|---|---|---|---|---|
| 01 | as designed (inner 0.8, scale estimate on, median) | an exploratory 24.19 | an exploratory −3.31 | an exploratory −4.19 |
| 02 | 01 with inner 0.5 | an exploratory 25.66 | an exploratory −1.84 | an exploratory −2.62 |
| 03 | 02 with the scale estimate off | an exploratory 25.56 | an exploratory −1.94 | an exploratory −2.67 |

No attempt met the bar, so no attempt went to val. Means over the 20 sequences
from the dev base: LK stride 8 an exploratory 27.50, LK stride 12 an
exploratory 26.15. Each attempt had a lower mean than LK stride 12, which uses
the same detector calls; the best attempt (02, best of 3) was an exploratory
0.49 below it. The same statistic with LK stride 12 in place of an attempt is
an exploratory −1.86 (CI lower bound; mean difference an exploratory −1.35),
so on these sequences LK at stride 12 itself is an exploratory 0.86 short of
the bar on this statistic.

## What the diagnosis showed (exploratory dev diagnostics, dev GT for diagnosis only)
`scripts/d8_carrier_diag.py` carries GT boxes 12 frames from a start every 24
frames with each carrier alone (no detector, no association) and compares
them with GT (7,679 boxes at 12 frames):
- Attempt 01 (`research/diagnostics/d8_attempt01_carrier_diag_dev.txt`): mean
  IoU with GT at 12 frames LK an exploratory 0.647, RAFT an exploratory 0.627.
  The scale error was not larger for RAFT; the loss was centre drift (an
  exploratory 0.181 vs an exploratory 0.164 box sides). On
  boxes whose GT centre moved at least 0.15 of the box side in 12 frames, the
  RAFT box covered a median of an exploratory 0.30 of the GT motion and the
  LK box an exploratory 0.54 (`scripts/d8_carrier_gain.py`,
  `research/diagnostics/d8_attempt01_carrier_gain_dev.txt`, part 1). The reading that background inside the box
  pulled the median toward zero motion led to attempt 02; it was not tested
  apart from that attempt.
- Attempt 02 (`research/diagnostics/d8_attempt02_carrier_diag_dev.txt`): centre
  drift at 12 frames level with LK (an exploratory 0.163 vs an exploratory
  0.164 box sides); scale error larger (mean |log area ratio| an exploratory
  0.260 vs an exploratory 0.244). A box that keeps its size has an exploratory
  0.234 on the same GT boxes (same file, part 2), which led to
  attempt 03; attempt 03's mean HOTA was an exploratory 0.10 below attempt 02's.
- After attempt 02 the two carriers moved GT boxes about equally well in this
  diagnosis (mean IoU at 12 frames LK an exploratory 0.647, RAFT an
  exploratory 0.638).

## Compute of the carrier
RAFT-small flow at scale 0.5 on the RTX 4070 Ti: an exploratory mean of
39.0 ms per frame pair over the 20 sequences (pass A of the cache, timing
files in `runs/flow/train1/s0.5_u12/`; first pair of each sequence includes
warm-up), computed on every frame whatever the schedule. The box step and
the LK flow were not timed in D8.

## What this does not show
Whether a RAFT carrier is non-inferior to LK at stride 8 on DanceTrack val:
val was not run. Anything about settings not tried (other inner fractions,
the trimmed mean, flow at full resolution), other flow models, other ways of
using dense flow (per-pixel masks, occlusion checks), other strides,
detectors or benchmarks.

## Next
Goal 06 has one direction left (K = 2); the owner decides whether to open it
or to hold a concept review.
