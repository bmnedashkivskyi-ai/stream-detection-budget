# Outcome: D4 (Goal 03, direction 1), appearance trigger under a 128-frame windowed call budget

Date: 2026-11-05 · Status: closed negative on the dev proxy (Ledger
`Direction-closed` 2026-11-05 "D4 (Goal 03, direction 1): negative on the
dev proxy"; owner Ruling "Owner closes D4 after attempt 6 of 10")

## What was run
Six of the ten allowed attempts, one change at a time, on 5 DanceTrack train
sequences (dancetrack0006, 0008, 0012, 0032, 0051), with the torchvision
Faster R-CNN R50-FPN v2 detector (COCO person), the LK tracker of
`sdb/track.py`, the appearance signal of `sdb/appearance.py` (cosine of
ImageNet ResNet-18 embeddings of a track's current box and its last matched
detection box) and the windowed schedule `WindowedTrigger`: frame 1 called,
frames 2..n split into windows of W frames with W/16 calls each (floor(r/16)
for a last window of r frames), calls placed by the signal rule subject to a
minimum gap and a pace bound of B calls ahead of stride pace, a maximum gap,
and a spaced catch-up that spends what is left of a window. Each attempt was
computed twice and accepted only when its CSV and tracker files were
byte-identical, and each met the per-sequence cap of 1 + floor((n − 1)/16)
calls. Every-frame and 16-phase stride 16 numbers come from
`results/d1_dev_base.csv`. DanceTrack val was not downloaded or scored, so it
remains unspent, and G-0010..G-0012 have no result.

## Dev proxy results (exploratory, 5 train sequences, not gate evidence)
From `python -m sdb.gate_stats proxy results/d1_dev_base.csv
results/d4_dev_attemptNN.csv`; bars: trigger − every frame ≥ −5 HOTA points,
and (trigger − stride 16)/stride 16 ≥ 0.05.

| Attempt | Change | Trigger − every frame | Relative to stride 16 |
|---|---|---|---|
| 01 | as designed (W 128, B 2, min_gap 8, max_gap 32, τ 0.8118, φ 0.25) | an exploratory −5.33 | an exploratory +0.0467 |
| 02 | 01 with τ 0.7778 | an exploratory −6.28 | an exploratory +0.0078 |
| 03 | 01 with B 4 | an exploratory −6.00 | an exploratory +0.0195 |
| 04 | 01 with B 1 | an exploratory −6.61 | an exploratory −0.0057 |
| 05 | 01 with max_gap 24 | an exploratory −5.58 | an exploratory +0.0366 |
| 06 | 01 with W 256 | an exploratory −6.10 | an exploratory +0.0153 |

No attempt met either bar, so no attempt went to val. The best attempt
(01, best of 6) was short of both bars.

## What the diagnosis showed (exploratory dev diagnostics)
- In attempt 01, an exploratory 278 of 317 trigger calls were fired by the
  signal rule, 24 by the maximum gap and 15 by catch-up, with 60 gaps of
  24 frames or more over the five sequences
  (`research/diagnostics/d4_attempt01_diag_dev.txt`).
- Each of the five single changes tried from attempt 01 (a lower τ, B of 1
  or 4, a maximum gap of 24, a window of 256) scored lower than attempt 01
  on both proxy numbers.

## Compute of the signal (exploratory dev, attempt 01, mean ms per frame)
From `results/d4_dev_attempt01.csv.timing.json`: crop + embedding an
exploratory 10.0–17.2 ms, JPEG decode an exploratory 3.4–4.7 ms, LK flow an
exploratory 13.4–26.0 ms, per sequence, on every frame, against the
detector's median 47–49 ms per frame recorded in the D1 Design Note.

## What this does not show
Whether a windowed appearance trigger beats a fixed stride on DanceTrack val:
val was not run. Anything about window lengths, pace bounds or gaps not
tried, other budgets, embeddings, trackers or benchmarks, or live streams
(the last window is sized with the sequence length).

## Next
Goal 03 has one direction left (K = 2); the owner decides whether to open it
or to hold a concept review.
