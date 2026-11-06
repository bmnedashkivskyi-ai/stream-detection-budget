# Goal Note: Appearance trigger at 1 in 12 calls vs fixed stride 8 on DanceTrack (call savings at equal HOTA)

Date: 2026-11-06 · Status: closed negative (refuted within the tested scope) 2026-11-06 (Ledger Goal-closed 2026-11-06 · Goal 04 refuted within the tested scope)

Commit this note and record a `Goal-opened` Ledger entry before the
first direction under it (spec §4.6, ADR-0006). The numbers below are
fixed at commit time; changing them is a human Ruling in the Ledger.

## Question
On DanceTrack, with the LK tracker carrying boxes between detector calls
and each track's appearance consistency (ImageNet ResNet-18 embedding of
its current box against its last matched detection) as the trigger signal,
can a schedule using a third fewer detector calls than a fixed stride of 8
(at most 1 + floor((n − 1)/12) calls on an n-frame sequence) keep HOTA
not worse than the 8-phase-mean stride 8, within a non-inferiority margin
of 1 HOTA point?

## What counts as an answer
- Positive: a direction passes its pre-committed gates on DanceTrack val
  (25 sequences, unspent): the lower bound of the 95% paired bootstrap CI
  of the per-sequence difference (trigger − 8-phase-mean stride 8) in HOTA
  is above −1, with calls on every sequence at most 1 + floor((n − 1)/12).
- Negative: K directions close without passing, or a concept review rules
  it refuted. Scope: torchvision Faster R-CNN R50-FPN v2 (COCO person), the
  LK tracker of `sdb/track.py`, ImageNet ResNet-18 appearance embedding,
  DanceTrack val, 1 in 12 against stride 8, the schedules tried.

## Prior evidence
- Goal 03, D4 (research/designs/2026-11-05-windowed-appearance-trigger.outcome.md,
  claim audit clear): at 1 in 16 with a 128-frame windowed budget, best of
  6 attempts an exploratory −5.33 HOTA points against every frame and an
  exploratory +0.0467 relative to the 16-phase stride 16 on 5 dev train
  sequences; not the bars of −5 and 0.05.
- Goal 02, D3 (research/designs/2026-11-05-lk-appearance-trigger.outcome.md,
  claim audit clear): at 1 in 16 with per-frame credit, best of 7 an
  exploratory +0.0305 relative to stride 16; under phase-0 stride 16, the
  Spearman correlation of appearance similarity with IoU to GT was larger
  in absolute value than that of frames since the last call on all five
  dev sequences (exploratory dev).
- Fixed-stride curve on the 5 dev train sequences, phase 0, earlier code
  (results/baseline_curve_train_dev.csv, results/baseline_curve_train_dev_sparse.csv,
  COMBINED_SEQ rows): stride 8 an exploratory 26.21 HOTA, stride 16 an
  exploratory 22.88. Not run: 8-phase stride 8 or stride 12 with the
  current code.
- Ledger: Concept-review 2026-11-06 · Goal 03 after D4; Goal-closed
  2026-11-06 · Goal 03 revised.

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
- 2026-11-06 · research/designs/2026-11-06-windowed-trigger-1in12.md · closed negative on the dev proxy (D5)
