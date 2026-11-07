# Goal Note: Learned call policy at 1 in 12 calls vs fixed stride 8 on DanceTrack

Date: 2026-11-06 · Status: closed negative (refuted within the tested scope) 2026-11-07 (Ledger Goal-closed 2026-11-07 · Goal 05 refuted within the tested scope)

Commit this note and record a `Goal-opened` Ledger entry before the
first direction under it (spec §4.6, ADR-0006). The numbers below are
fixed at commit time; changing them is a human Ruling in the Ledger.

## Question
On DanceTrack, with the LK tracker carrying boxes between detector calls,
can a small model trained to decide when to call the detector, from several
cheap per-frame features of the tracker state (among them appearance
consistency, frames since the last call, motion and track counts), keep
HOTA not worse than the 8-phase-mean fixed stride 8, within a
non-inferiority margin of 1 HOTA point, while making at most
1 + floor((n − 1)/12) calls on an n-frame sequence (a third fewer than
stride 8)?

## What counts as an answer
- Positive: a direction passes its pre-committed gate on DanceTrack val
  (25 sequences, unspent): the lower bound of the 95% paired bootstrap CI
  of the per-sequence difference (policy − 8-phase-mean stride 8) in HOTA
  is above −1, with calls on every sequence at most 1 + floor((n − 1)/12).
- Negative: K directions close without passing, or a concept review rules
  it refuted. Scope: torchvision Faster R-CNN R50-FPN v2 (COCO person), the
  LK tracker of `sdb/track.py`, the features and model families tried,
  trained on DanceTrack train1 sequences outside the dev set, DanceTrack
  val, 1 in 12 against stride 8.

## Data
- Training: the 15 DanceTrack train1 sequences not in the dev set (train1
  has 20; data_manifest/README.md); their ground truth may be used for
  training labels.
- Dev (iteration and proxy): dancetrack0006, 0008, 0012, 0032, 0051, as in
  Goals 01–04; never used for training.
- Gate: DanceTrack val (25 sequences), unspent.

## Prior evidence
- research/summary-2026-11-06-goals-01-04.md (claim audit clear): five
  directions with hand-set rules on one signal did not meet their dev bars;
  at 1 in 12, D5's best of 3 was an exploratory −1.23 HOTA against the
  8-phase stride 8 on the 5 dev sequences, and each D5 attempt had a lower
  5-sequence mean than the 12-phase stride 12 (an exploratory 25.50).
- Ledger: Goal-closed 2026-11-06 · Goal 04 refuted within the tested scope.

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
- 2026-11-06 · research/designs/2026-11-06-learned-call-policy.md · closed negative on the dev proxy (D6)
- 2026-11-06 · research/designs/2026-11-06-call-gain-policy.md · closed negative, G-0015 failed on val (D7)
