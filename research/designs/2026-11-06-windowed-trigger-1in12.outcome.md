# Outcome: D5 (Goal 04, direction 1), windowed appearance trigger at 1 in 12 calls against fixed stride 8

Date: 2026-11-06 · Status: closed negative on the dev proxy (Ledger
`Direction-closed` 2026-11-06 "D5 (Goal 04, direction 1): negative on the
dev proxy"; owner Ruling "Owner closes D5 after attempt 3 of 10")

## What was run
Three of the ten allowed attempts, one change at a time, on 5 DanceTrack train
sequences (dancetrack0006, 0008, 0012, 0032, 0051), with the torchvision
Faster R-CNN R50-FPN v2 detector (COCO person), the LK tracker of
`sdb/track.py`, the appearance signal of `sdb/appearance.py` (cosine of
ImageNet ResNet-18 embeddings of a track's current box and its last matched
detection box) and the windowed schedule `WindowedTrigger` at budget 12:
frame 1 called, frames 2..n split into windows of 96 frames with 8 calls each
(floor(r/12) for a last window of r frames), calls placed by the signal rule
subject to a minimum gap and a pace bound of 2 calls ahead of stride-12 pace,
a maximum gap, and a spaced catch-up. Each attempt was computed twice and
accepted only when its CSV and tracker files were byte-identical, and each
met the per-sequence cap of 1 + floor((n − 1)/12) calls. Every-frame, 8-phase
stride 8 and 12-phase stride 12 numbers come from `results/d5_dev_base.csv`
(computed twice, A == B). DanceTrack val was not downloaded or scored, so it
remains unspent, and G-0013 has no result.

## Dev proxy results (exploratory, 5 train sequences, not gate evidence)
From `python -m sdb.gate_stats proxy-s8 results/d5_dev_base.csv
results/d5_dev_attemptNN.csv`; bar: mean trigger HOTA − mean 8-phase stride 8
HOTA ≥ 0.

| Attempt | Change | Trigger − stride 8 (HOTA points) |
|---|---|---|
| 01 | as designed (W 96, A 8, B 2, min_gap 6, max_gap 16, τ 0.8118, φ 0.25) | an exploratory −1.66 |
| 02 | 01 with min_gap 9 | an exploratory −1.29 |
| 03 | 02 with φ 0.5 | an exploratory −1.23 |

No attempt met the bar, so no attempt went to val. The best attempt (03, best
of 3) was short of it. Means over the 5 sequences from the dev base: every
frame an exploratory 30.84, stride 8 an exploratory 26.34, stride 12 an
exploratory 25.50; each of the three attempts had a lower mean than the
12-phase stride 12, which uses the same number of calls.

## What the diagnosis showed (exploratory dev diagnostics)
- Attempt 01: 19 gaps of 24 frames or more over the five sequences; calls
  were spent at the minimum gap early in a window and the window then waited
  for its end (`research/diagnostics/d5_attempt01_diag_dev.txt`).
- Attempts 02 and 03 reduced those gaps (8, then 3, all 3 on dancetrack0032)
  without bringing the mean to stride 8 (`d5_attempt02_diag_dev.txt`,
  `d5_attempt03_diag_dev.txt`).
- The three proxy values differ by an exploratory 0.43. Fixed strides vary
  by phase alone with a per-sequence population standard deviation of an
  exploratory 0.66–2.87 HOTA on these five sequences
  (`d5_attempt03_diag_dev.txt`); no noise estimate for a 5-sequence mean was
  computed, so whether the three attempts differ beyond noise is not shown.

## Compute of the signal (exploratory dev, attempt 01, mean ms per frame)
From `results/d5_dev_attempt01.csv.timing.json`: crop + embedding an
exploratory 9.4–16.7 ms, JPEG decode an exploratory 3.2–4.4 ms, LK flow an
exploratory 12.1–24.1 ms, per sequence, on every frame.

## What this does not show
Whether this trigger is non-inferior to stride 8 on DanceTrack val: val was
not run. Anything about settings not tried, other budgets, embeddings,
trackers or benchmarks, or live streams (the last window is sized with the
sequence length).

## Next
Goal 04 has one direction left (K = 2); the owner decides whether to open it
or to hold a concept review.
