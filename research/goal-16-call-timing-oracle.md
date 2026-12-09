# Goal Note: Goal 16: oracle bound for call timing with the LK carrier on dev

Date: 2026-12-07 · Status: closed 2026-12-08: the owner's rule reopens the call-timing line (D22, exploratory, no gate, 20 train1 dev sequences); the owner's Ruling (2026-12-08 · Ruling · Goal 16 outcome) takes the exploratory oracle − best-phase contrast at 1 in 12 (about +1 HOTA) as the ceiling for a call policy; outcome note research/designs/2026-12-07-d22-call-timing-oracle.outcome.md

Commit this note and record a `Goal-opened` Ledger entry before the
first direction under it (spec §4.6, ADR-0006). The numbers below are
fixed at commit time; changing them is a human Ruling in the Ledger.

## Question
On the dev data of Goals 01–05 (all 20 DanceTrack train1 sequences: the 5
dev sequences of D1–D5 and the 15 training sequences of Goal 05), how much
HOTA can a call schedule that reads ground truth gain over a fixed stride
with the same number of expensive detector calls, with the LK carrier
(`sdb/track.py`, carrier "lk") and the existing Faster R-CNN train1
detection cache, at call budgets of 1 in 8, 1 in 12 and 1 in 16?

The schedule reads ground truth, so it runs on dev data only and is
exploratory by construction. It never produces a gate. It is a heuristic
oracle (segment DP on a box-error proxy; owner's choice), not the
HOTA-optimal schedule, so its gain is a lower bound on the gain of the
best schedule, and a schedule that does not read ground truth would
recover at most part of it.

## What counts as an answer
Owner's decision rule (Ledger 2026-12-07 · Ruling · Goal 16 decision
rule), at 1 in 12. Per sequence, gain = HOTA(oracle) − HOTA(fixed stride
12, mean over its 12 phases); mean over the 20 sequences; paired bootstrap
95% CI (10,000 resamples over sequences, fixed seed).
- Reopen the call-timing line: CI lower bound ≥ +1.0 HOTA.
- Close the call-timing line: CI upper bound < +1.0 HOTA. Scope: this
  oracle, this carrier and detector, these 20 sequences.
- Otherwise inconclusive: the owner decides.
1 in 8 and 1 in 16 are reported the same way and do not decide.

## Prior evidence
- Goals 01–05 (D1–D7) tried call rules at 1 in 16 and 1 in 12 (LK point
  survival, Kalman uncertainty, appearance consistency, a learned call-gain
  policy). D2 stopped before any attempt; none of the hand-designed
  triggers met its dev bar; the learned call-gain policy D7 met its dev bar
  on five sequences as the best of two attempts, after seven attempts of an
  earlier label (D6), and then failed G-0015 on DanceTrack val
  (paper/paper.md §4.1).
- LK fixed stride on DanceTrack val (paper/table_levels.csv): stride 8
  HOTA 30.72, stride 12 29.42. These are gate-data numbers, cited only to
  size the decision rule; val is not touched by this Goal.
- D6 predicted the current box error e_t from tracker state with an
  exploratory Spearman of 0.667 (sequence-grouped 5-fold CV on the 15
  training sequences), yet none of its seven attempts met the dev proxy
  (research/designs/2026-11-06-learned-call-policy.outcome.md). Predicting
  the error did not turn into HOTA over stride 8; whether well-timed calls
  can gain at all was never measured.

## Stop rules
- Max directions K: 1
- Concept review every M consecutive negative directions: 3
- Resource budget: CPU only, about 3–4 h with duplicate runs; calendar
  time to 2026-12-09. No dev iteration: the oracle's settings are fixed
  in the Design Note before its run.

At each concept review the human chooses: continue (the next direction
names which negatives it is designed around), revise the concept (close
this Goal, open a new one), or refuted (close this Goal as negative
within the tested scope).

## Directions
<Appended as they open. Each line: date · Design Note path · outcome.>
- 2026-12-07 · research/designs/2026-12-07-d22-call-timing-oracle.md · reopen by the owner's rule. Exploratory, 20 train1 dev sequences; the oracle is the GT-selected best of a schedule family scored on the same GT. Oracle − phase-mean stride at 1 in 12: an exploratory +3.12, CI [2.16, 4.15]. Oracle − best phase: an exploratory +1.04, CI [0.45, 1.67] at 1 in 8; an exploratory +1.01, CI [−0.004, 1.93] at 1 in 12; an exploratory +0.34, CI [−0.67, 1.22] at 1 in 16. The oracle's call frames have lower own-detection error than the stride's (an exploratory 0.1691 vs an exploratory 0.2014 at 1 in 12), a GT-only signal. Outcome research/designs/2026-12-07-d22-call-timing-oracle.outcome.md
