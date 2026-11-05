# Outcome: D2 (Goal 02, direction 1), Kalman + appearance budgeted trigger

Date: 2026-11-05 · Status: closed before any attempt (Ledger
`Direction-closed` 2026-11-05 "D2 (Goal 02, direction 1): closed before any
attempt, carrier unfit")

## What was run
The Kalman tracker of `sdb/kalman.py` (SORT-style, IoU association, noise
values from the Design Note) was run on the 5 DanceTrack train dev
sequences (dancetrack0006, 0008, 0012, 0032, 0051) under every-frame
detection and fixed strides, with the cached Faster R-CNN detections.
The two Kalman baseline runs (baseline curve and dev base) were each
computed twice and accepted only when both copies were byte-identical;
the diagnosis variants below were run once. No trigger attempt ran, τ was not calibrated, no gate
(G-0004..G-0006) was evaluated, and DanceTrack val was not downloaded.

## Results (exploratory dev, not gate evidence)
Means over the 5 sequences of per-sequence HOTA
(`research/diagnostics/d2_stop_checks_dev.txt`):

| Schedule | Kalman (exploratory dev) | Pre-registered stop bar |
|---|---|---|
| every frame | an exploratory 25.63 | 28.84 |
| stride 16, 16-phase mean | an exploratory 16.31 | 22.36 |

Both values are below their bars, so the pre-registered stop (decisions-log
OC-013) fired before attempt 1.

## What the diagnosis showed (exploratory dev diagnostics)
From `research/diagnostics/d2_kf_every_gap_dev.txt` (combined-sequence
HOTA, one change at a time from the frozen tracker):
- Taking the box's aspect ratio from the detection at each update raised
  every-frame HOTA from an exploratory 25.71 to an exploratory 29.41, near
  the LK tracker's exploratory 30.24 on the same sequences
  (`results/baseline_curve_train_dev.csv`). That the specified noise values
  leave the aspect ratio nearly frozen is an untested explanation: no gain
  was measured. V0 reproduced the committed curve exactly; no separate
  defect audit of the code was run.
- No variant raised phase-0 stride 16 above an exploratory 16.57, against
  an exploratory 22.88 for the LK tracker
  (`results/baseline_curve_train_dev_sparse.csv`, a single phase-0 run).
  On these 5 sequences the Kalman tracker (constant-velocity prediction
  between calls) scored lower combined HOTA at phase-0 stride 16 than the
  LK tracker; the carrier was not isolated from the trackers' other
  differences (association, reported box).

## What this does not show
Nothing about the appearance-consistency trigger: it never ran. Nothing
about Kalman trackers in general: one parametrisation was tried, on 5 dev
sequences, without tuning.

## Next
Owner Ruling 2026-11-05 "Goal 02 carrier changed: LK flow carries boxes,
the confidence is appearance consistency".
