# Summary: Goal 05, learned call policy at 1 in 12 against stride 8 on DanceTrack

Date: 2026-11-07 · Status: Goal 05 closed negative (refuted within the tested
scope; Ledger Goal-closed 2026-11-07). Continues
research/summary-2026-11-06-goals-01-04.md, which covers Goals 01–04 (all
closed, no gate evaluated there).

## The question
Can a small model trained to decide when to call the detector (torchvision
Faster R-CNN R50-FPN v2, COCO person), from 13 cheap per-frame features of the
LK tracker's state and an ImageNet ResNet-18 appearance signal, keep HOTA not
worse than the 8-phase-mean fixed stride 8 within 1 HOTA point while making at
most 1 + floor((n − 1)/12) calls on an n-frame sequence? Gate: lower bound of
the 95% paired bootstrap CI of per-sequence (policy − stride 8) HOTA on
DanceTrack val above −1. Training used 15 DanceTrack train1 sequences, the dev
proxy 5 other train1 sequences, the gate the 25 val sequences.

## The two directions

| Direction | Label the model learned | Dev (5 sequences, exploratory) | Val (gate) |
|---|---|---|---|
| D6 | current box error e_t | best of 7 attempts an exploratory −0.13 HOTA against stride 8 (bar ≥ 0); not met | not run (G-0014 has no result) |
| D7 | call gain over the next 4 frames (deferred minus called, frame-matched across stride-16 phases) | attempt 02 (best of 2, after 7 in D6) an exploratory +0.578; met | G-0015 failed: −1.862405259168091 against the bar > −1 (blind recompute equal) |

Sources: research/designs/2026-11-06-learned-call-policy.outcome.md (D6) and
research/designs/2026-11-06-call-gain-policy.outcome.md (D7), each with a
clear claim audit; research/gates/G-0015.toml.

## Reading of the val result (results critique, wording accepted by the owner)
On val, non-inferiority within 1 HOTA point is not shown. The policy is worse
than the 8-phase stride 8 (95% CI of the mean difference [−1.86, −0.51]), but
being worse by more than 1 point is not shown. An advantage over the 12-phase
stride 12 at about the same call count is not shown (+0.15, 95% CI
[−0.40, +0.63]). The dev result that sent D7 to val was best of 2 D7 attempts
after 7 in D6; selection on 5 sequences is the most likely reason dev and val
disagree, not separable from a dev/val difference (Ledger Ruling 2026-11-07
"Owner accepts the critic's wording for G-0015").

## What this does and does not show
Within the tested setup (this detector, the LK tracker, these features and
model family, these two labels, the 96-frame windowed schedule at 1 in 12),
the learned policy did not keep stride-8 quality on DanceTrack val. Nothing is
shown about learned call policies in general, other labels, features, models,
schedules, budgets, trackers, detectors, benchmarks or live streams.

## Process notes
- The 5-sequence dev proxy let a result through that val did not confirm; its
  noise was never estimated (Ledger results-critique of G-0015, finding 2).
- Independent checks caught the orchestrator's spec defects before runs (an
  empty θ row set in D6, a label term constant within a segment in D7), a
  missing code guard against dev sequences in training, and overstated or
  unlabelled sentences in both outcome notes (research/process-log.md, Review
  rounds).
- DanceTrack val has been used once, for G-0015.
