# Goal Note: LK with motion correction at fixed stride 12 vs the LK tracker at stride 8 (SportsMOT)

Date: 2026-11-14 · Status: closed negative within the tested scope, 2026-11-17 (Ledger Goal-closed; D12 and D13 closed negative on the dev pin rule, no gate evaluated, SportsMOT val not used by either)

Commit this note and record a `Goal-opened` Ledger entry before the
first direction under it (spec §4.6, ADR-0006). The numbers below are
fixed at commit time; changing them is a human Ruling in the Ledger.

## Question
Can the LK tracker carry boxes between expensive-detector calls well enough
at a fixed stride of 12 that it is not worse than LK at a fixed stride of 8,
when its box motion is corrected by a motion model built from the
expensive detector's own boxes (for example a velocity term from the last
two matched detections), with no second detector? The setup is the
torchvision Faster R-CNN R50-FPN v2 detector (COCO person) at stride 12
(all 12 phases) against LK at stride 8 (all 8 phases); the carrier adds no
detector, so the expensive-detector calls fall to 8/12 of stride 8's.

## What counts as an answer
- Positive: a direction passes its pre-committed gates on the gate data: HOTA, lower bound of the 95% paired bootstrap CI of the
  per-sequence difference (12-phase mean stride 12 − 8-phase mean LK
  stride 8) > −1; mean IDSW difference ≤ 0; mean MOTA difference ≥ 0.
  DetA is reported, not gated.
- Negative: K directions close without passing, or a concept review rules
  it refuted. Scope: this expensive detector, the carriers tried, the gate
  data, fixed strides 12 and 8.

## Data
- Dev: SportsMOT train (45 sequences); the R50 cache and the LK stride-8
  and stride-12 base (results/d10_dev_base.csv) exist.
- Gate: SportsMOT val (45 sequences), second use (first: G-0018, G-0019).
  The LK stride-8 val arm exists (results/d10_val_lk.csv). DanceTrack val
  is not used (used twice).

## Prior evidence
- Parked finding 2026-11-09 "Goal 06 reserve: LK carrier with motion
  correction" (Ledger).
- Goal 06 selection analysis (research/designs/2026-11-09-goal06-direction2-selection.md,
  DanceTrack train1, 20 sequences): an oracle that moves each box by its
  GT person's centre motion, size kept, at stride 12 gives an exploratory
  +3.66 HOTA over LK stride 8 (CI lower an exploratory +2.56); LK at
  stride 12 gives an exploratory −1.35 (CI lower an exploratory −1.86).
  D8's diagnosis: on boxes whose GT centre moved at least 0.15 of the box
  side in 12 frames, the LK box covers a median of an exploratory 0.54 of
  the GT centre motion
  (research/designs/2026-11-07-raft-carrier.outcome.md). Not measured on
  SportsMOT.
- D2 (Goal 02): a SORT-style Kalman tracker (research/designs/2026-11-05-kalman-appearance-trigger.outcome.md);
  the parked finding above calls its carrier weak on DanceTrack. A motion
  term here corrects LK rather than replacing it.
- D10 (Goal 07) on SportsMOT val: a light-detector carrier at stride 12
  passed HOTA and IDSW but was worse on MOTA (−3.26) and DetA (−0.30)
  (research/designs/2026-11-10-gated-light-carrier.outcome.md).

## Stop rules
- Max directions K: 2
- Concept review every M consecutive negative directions: 3
- Resource budget: 2 GPU-hours (the carrier runs on CPU) and calendar time
  to 2026-11-21

At each concept review the human chooses: continue (the next direction
names which negatives it is designed around), revise the concept (close
this Goal, open a new one), or refuted (close this Goal as negative
within the tested scope).

## Directions
<Appended as they open.>
- 2026-11-16 · research/designs/2026-11-16-gated-velocity-lk.md · closed negative on the dev pin rule 2026-11-16 (D12; 1 of 10 attempts, no gate evaluated)
- 2026-11-16 · research/designs/2026-11-16-background-masked-lk.md · closed negative on the dev pin rule 2026-11-17 (D13; 2 of 10 attempts, no gate evaluated)
