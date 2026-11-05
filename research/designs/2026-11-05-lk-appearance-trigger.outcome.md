# Outcome: D3 (Goal 02, direction 2), appearance-consistency budgeted trigger on the LK tracker

Date: 2026-11-05 · Status: closed negative on the dev proxy (Ledger
`Direction-closed` 2026-11-05 "D3 (Goal 02, direction 2): negative on the
dev proxy"; owner Ruling "Owner closes D3 after attempt 7 of 10")

## What was run
Seven of the ten allowed attempts of the budgeted trigger, one change at a
time, on 5 DanceTrack train sequences (dancetrack0006, 0008, 0012, 0032,
0051), with the torchvision Faster R-CNN R50-FPN v2 detector (COCO person),
the LK tracker of `sdb/track.py` carrying boxes between calls, and as the
trigger's confidence the cosine similarity of ImageNet ResNet-18 embeddings
of a track's current box and of its last matched detection box, at a call
budget of 1 in 16 frames. Each attempt was computed twice and accepted only
when its CSV and tracker files were byte-identical. The every-frame and
16-phase stride 16 numbers come from `results/d1_dev_base.csv` (same
tracker and detections). DanceTrack val was not downloaded or scored, so it
remains unspent, and G-0007..G-0009 have no result.

## Dev proxy results (exploratory, 5 train sequences, not gate evidence)
From `python -m sdb.gate_stats proxy results/d1_dev_base.csv
results/d3_dev_attemptNN.csv`; bars: trigger − every frame ≥ −5 HOTA
points, and (trigger − stride 16)/stride 16 ≥ 0.05.

| Attempt | Change | Trigger − every frame | Relative to stride 16 |
|---|---|---|---|
| 01 | as designed (τ 20th pct = 0.8118, φ 0.25, C_max 4) | an exploratory −5.83 | an exploratory +0.0265 |
| 02 | τ 10th pct (0.7778) | an exploratory −7.00 | an exploratory −0.0216 |
| 03 | 02 + C_max 2 | an exploratory −6.70 | an exploratory −0.0095 |
| 04 | 01 + min_gap 8 | an exploratory −5.74 | an exploratory +0.0300 |
| 05 | 04 + C_max 2 | an exploratory −6.33 | an exploratory +0.0058 |
| 06 | 04 + C_max 8 | an exploratory −5.73 | an exploratory +0.0305 |
| 07 | 06 + τ 10th pct | an exploratory −7.56 | an exploratory −0.0447 |

No attempt met either bar, so no attempt went to val. The best attempts
(04 and 06, best of 7) stayed short of both bars.

## What the diagnosis showed (exploratory dev diagnostics)
- Under phase-0 stride 16, the Spearman correlation of a track's appearance
  similarity with its IoU to the best-matching GT box was an exploratory
  +0.546, +0.567, +0.295, +0.142 and +0.535 on the five sequences, against
  an exploratory −0.225, −0.292, −0.216, −0.129 and −0.240 for frames since
  the last call (`research/diagnostics/d3_attempt01_diag_dev.txt`). On all
  five dev sequences the absolute correlation was larger for appearance
  similarity than for frames since the last call (on dancetrack0032 only
  marginally); this is a correlation on dev, not a test of a schedule.
- In attempt 01 the rule fired on an exploratory 305 of 319 calls, with a
  median gap of 16 frames on every sequence (same file).
- In these 7 attempts, the changes that let the rule hold calls back
  (02, 03, 07) scored lower than attempt 01, and so did capping saved
  credit at C_max 2 (05). Of the two best attempts (best of 7), attempt 04
  added min_gap 8 to attempt 01's rule, and attempt 06 added min_gap 8 and
  C_max 8.

## Compute of the signal (exploratory dev, attempt 04, mean ms per frame)
From `results/d3_dev_attempt04.csv.timing.json`: crop + embedding an
exploratory 10.2–17.1 ms, JPEG decode an exploratory 3.5–4.9 ms, LK flow
an exploratory 13.3–26.2 ms, per sequence, on every frame, against the
detector's median 47–49 ms per frame recorded in the D1 Design Note.

## What this does not show
Whether the appearance trigger beats a fixed stride on DanceTrack val: val
was not run. Anything about other budgets, credit schemes, embedding models
(only ImageNet ResNet-18 was tried), trackers or benchmarks. The
correlation above is between a signal and box error on dev, not a test of
any schedule's HOTA.

## Next
K = 2 of Goal 02 is reached: a Concept-review of Goal 02 is due.
