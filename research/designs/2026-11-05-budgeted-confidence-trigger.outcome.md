# Outcome: D1 budgeted confidence trigger at 1 in 16 detector calls

Date: 2026-11-05 · Outcome: closed negative on the dev proxy, gates not evaluated
Design Note: research/designs/2026-11-05-budgeted-confidence-trigger.md
Iteration log: research/designs/2026-11-05-budgeted-confidence-trigger.iterations.md
Gates: G-0001, G-0002, G-0003 (committed; not evaluated; no `[result]`)

## What was run
Three of the ten allowed attempts of the budgeted trigger, one change at a
time, on 5 DanceTrack train sequences (dancetrack0006, 0008, 0012, 0032,
0051), with the torchvision Faster R-CNN R50-FPN v2 detector (COCO person)
and the LK point-survival tracker of `sdb/track.py`, at a call budget of
1 in 16 frames. Each run was computed twice and accepted only when both
copies were byte-identical. DanceTrack val was not downloaded or scored, so
it remains unspent.

## Dev proxy results (exploratory, 5 train sequences, not gate evidence)
Mean per-sequence HOTA difference, trigger minus every-frame detection
(proxy bar ≥ −5), and relative difference, trigger minus phase-mean
stride 16 over phase-mean stride 16 (proxy bar ≥ 0.05):

| Attempt | Change | Trigger − every frame (exploratory dev) | Relative to stride 16 (exploratory dev) |
|---|---|---|---|
| 1 | as designed (τ = 0.546875, φ = 0.25, C_max = 4) | an exploratory −7.89 | an exploratory −0.0584 |
| 2 | C_max 4 → 2 | an exploratory −7.66 | an exploratory −0.0490 |
| 3 | min_gap = 8 | an exploratory −6.66 | an exploratory −0.0078 |

No attempt met the proxy, so no attempt went to val, and the gates have no
result.

## What the diagnosis showed (exploratory dev diagnostics)
- In attempt 1, calls came in bursts (gaps of at most 4 frames) followed by
  long gaps of up to 64 frames (`research/diagnostics/d1_call_spacing.py`).
- On the 5 dev sequences under phase-0 stride 16, the Spearman correlation
  of a track's point-survival confidence with its IoU to the best-matching
  ground-truth box was an exploratory +0.19 to +0.27 on four sequences and
  an exploratory −0.08 on dancetrack0012, while frames since the last call
  correlated at an exploratory −0.13 to −0.29 on all five
  (`research/diagnostics/d1_conf_vs_iou_dev.txt`,
  `research/diagnostics/d1_signal_candidates_dev.txt`).

## Scope of the negative result
On these 5 dev sequences, with this detector, this LK tracker, this
budgeted rule and its three tried settings, at 1 in 16 calls, the trigger
did not reach the dev proxy. This says nothing about val, other detectors,
trackers, budgets, benchmarks, or confidence-triggered detection in
general. Seven of the ten allowed attempts were not used; the owner closed
the direction after attempt 3 (Ledger, 2026-11-05).
