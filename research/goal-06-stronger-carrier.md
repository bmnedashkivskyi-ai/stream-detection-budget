# Goal Note: Stronger box carrier at fixed stride 12 vs the LK tracker at stride 8 on DanceTrack

Date: 2026-11-07 · Status: closed positive within the tested scope, 2026-11-10 (Ledger Goal-closed; margin inside noise, see D9 outcome note)

Commit this note and record a `Goal-opened` Ledger entry before the
first direction under it (spec §4.6, ADR-0006). The numbers below are
fixed at commit time; changing them is a human Ruling in the Ledger.

## Question
On DanceTrack, with the torchvision Faster R-CNN R50-FPN v2 detector (COCO
person) called on a fixed stride of 12 frames (all 12 phases), can a box
carrier stronger than the LK tracker of `sdb/track.py` keep HOTA not worse
than the LK tracker with the detector on a fixed stride of 8 (all 8 phases),
within a non-inferiority margin of 1 HOTA point? The carrier's own compute
per frame is measured and reported next to the detector's.

## What counts as an answer
- Positive: a direction passes its pre-committed gate on DanceTrack val (25
  sequences): the lower bound of the 95% paired bootstrap CI of the
  per-sequence difference (new carrier, 12-phase-mean stride 12 − LK,
  8-phase-mean stride 8) in HOTA is above −1.
- Negative: K directions close without passing, or a concept review rules
  it refuted. Scope: this detector and its cached detections, DanceTrack
  val, fixed strides 12 and 8, the carriers tried.

## Data
- Gate: DanceTrack val (25 sequences), used a second time: G-0015 (Goal 05)
  evaluated a learned schedule with the LK tracker on it; the LK stride-8 and
  stride-12 HOTA on val are therefore already known (Ledger Ruling
  2026-11-07 "Goal 06 reuses DanceTrack val"). Claims name this reuse.
- Dev: DanceTrack train1 (20 sequences); its cached detections exist.

## Prior evidence
- research/summary-2026-11-06-goals-01-04.md and
  research/summary-2026-11-07-goal-05.md (claim audits clear): five Goals
  with the LK carrier; schedules driven by signals or learned models gave at
  most a weak, not demonstrated, gain over a uniform stride; on val the
  learned policy at 1 in 12 was worse than LK stride 8 (G-0015, failed).
- Ledger: Goal-closed 2026-11-07 · Goal 05 refuted within the tested scope.

## Stop rules
- Max directions K: 2
- Concept review every M consecutive negative directions: 3 (K = 2 is reached first)
- Resource budget: 10 GPU-hours and calendar time to 2026-11-14. Extending
  either is a human Ruling.

At each concept review the human chooses: continue (the next direction
names which negatives it is designed around), revise the concept (close
this Goal, open a new one), or refuted (close this Goal as negative
within the tested scope).

## Directions
- 2026-11-07 · research/designs/2026-11-07-raft-carrier.md · closed negative on the dev proxy (D8, 2026-11-09)
- 2026-11-09 · research/designs/2026-11-09-light-detector-carrier.md · closed positive within scope, G-0017 passed by 0.03 (D9, 2026-11-10)
