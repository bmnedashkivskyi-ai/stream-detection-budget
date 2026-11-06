# Goal Note: Appearance-consistency trigger under a windowed call budget vs fixed stride on DanceTrack

Date: 2026-11-05 · Status: closed revised 2026-11-06 (Ledger Goal-closed 2026-11-06 · Goal 03 revised)

Commit this note and record a `Goal-opened` Ledger entry before the
first direction under it (spec §4.6, ADR-0006). The numbers below are
fixed at commit time; changing them is a human Ruling in the Ledger.

## Question
On DanceTrack, with the LK tracker carrying boxes between detector calls
and each track's appearance consistency (ResNet-18 embedding of its current
box against its last matched detection) as the trigger signal, does a
schedule whose call budget is counted over a window, so that a call can be
taken before per-frame credit would allow it, keep HOTA within 5 points of
detecting every frame while beating a fixed stride of the same call count
(1 in 16) by at least 5% relative?

## What counts as an answer
- Positive: a direction passes its pre-committed gates on DanceTrack val
  (25 sequences, unspent), with the same three bars as Goals 01 and 02
  (within 5 HOTA points of every frame; at least 5% relative over the
  16-phase-mean stride 16; 95% paired bootstrap CI of the difference above
  0), with calls on every sequence at most 1 + floor((n − 1)/16), the
  phase-0 stride 16 count.
- Negative: K directions close without passing, or a concept review rules
  it refuted. Scope: torchvision Faster R-CNN R50-FPN v2 (COCO person), the
  LK tracker of `sdb/track.py`, ImageNet ResNet-18 appearance embedding,
  DanceTrack val, 1 in 16, the budget schemes tried.

## Prior evidence
- Goal 02, D3 (research/designs/2026-11-05-lk-appearance-trigger.outcome.md,
  claim audit clear): with per-frame credit accrual (1/16 per frame, a call
  only at credit ≥ 1), 7 attempts did not reach the dev proxy (best of 7:
  an exploratory +0.0305 relative to stride 16, an exploratory −5.73
  against every frame). Exploratory dev diagnostics there: appearance
  similarity correlated with box IoU to GT more strongly than elapsed time
  on all five dev sequences; schedules that held calls back scored lower.
- Goal 01, D1 (research/designs/2026-11-05-budgeted-confidence-trigger.outcome.md):
  the same credit scheme with LK point survival did not reach the dev proxy
  in 3 attempts.
- Ledger: Concept-review 2026-11-05 · Goal 02 after D2 and D3; Goal-closed
  2026-11-05 · Goal 02 revised.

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
