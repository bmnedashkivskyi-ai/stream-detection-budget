# Goal Note: Kalman + appearance confidence trigger vs fixed stride on DanceTrack

Date: 2026-11-05 · Status: closed (revised, Ledger Goal-closed 2026-11-05)

Commit this note and record a `Goal-opened` Ledger entry before the
first direction under it (spec §4.6, ADR-0006). The numbers below are
fixed at commit time; changing them is a human Ruling in the Ledger.

## Question
On DanceTrack, when a SORT-style Kalman tracker with an appearance-
consistency check carries boxes between detector calls, does triggering
the detector on that tracker's own confidence (motion uncertainty and
appearance consistency) keep HOTA within 5 points of detecting every frame
while beating a fixed stride of the same call budget (1 in 16) by at least
5% relative?

## What counts as an answer
- Positive: a direction passes its pre-committed gates on DanceTrack val
  (25 sequences, unspent): the same three bars as Goal 01 (within 5 HOTA
  points of every frame; at least 5% relative over the 16-phase-mean
  stride 16 with the same tracker; 95% paired bootstrap CI of the
  difference above 0), at 1 in 16 calls.
- Negative: K directions close without passing, or a concept review rules
  it refuted. Scope: torchvision Faster R-CNN R50-FPN v2 (COCO person),
  this Kalman + appearance tracker, DanceTrack val, 1 in 16.

## Prior evidence
- Goal 01, direction 1 (research/designs/2026-11-05-budgeted-confidence-trigger.outcome.md,
  claim audit clear): with an LK point-survival tracker, a budgeted
  confidence trigger did not reach the dev proxy in 3 attempts; the
  diagnosis there (exploratory, dev) found point-survival confidence
  predicted box error no better than elapsed time, and results improved as
  call spacing approached the stride's. This Goal changes the tracker and
  so the signal; it keeps every other part of the comparison.
- Baselines for the LK tracker (results/baseline_curve_train_dev*.csv,
  results/d1_dev_base.csv) do not carry over as numbers: the stride and
  every-frame baselines are re-measured with the new tracker.

## Stop rules
- Max directions K: 2
- Concept review every M consecutive negative directions: 3 (K = 2 is reached first)
- Resource budget: 10 GPU-hours and calendar time to 2026-11-12. Extending
  either is a human Ruling.

At each concept review the human chooses: continue (the next direction
names which negatives it is designed around), revise the concept (close
this Goal, open a new one), or refuted (close this Goal as negative
within the tested scope).

## Directions
