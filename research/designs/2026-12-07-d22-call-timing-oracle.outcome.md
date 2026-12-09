# Outcome: D22 (Goal 16, direction 1), segment-DP call-timing oracle vs fixed stride, LK, 20 DanceTrack train1 sequences

Date: 2026-12-08 · Status: exploratory, no gate; the owner's decision rule
gives "reopen"; results critique blocking (claims), decided by Ruling
2026-12-08 "D22 claims: accept the critic's conditions"; owner's Ruling
2026-12-08 "Goal 16 outcome: call-timing line reopened, ceiling taken as
about +1 HOTA over the best phase".

All results below come from dev data only (the 20 DanceTrack train1
sequences; none shared with DanceTrack val or train2), and the oracle reads
the ground truth of the same sequences it is scored on. Each result number
is labelled exploratory; none is gate evidence.

## What was run
- One oracle configuration, fixed in the Design Note before its run (best
  of 1, no iteration): per sequence a table of the box error (1 − mean best
  IoU of GT boxes with reported boxes) of frame a's detections (score ≥ 0.5)
  moved by the LK box step to each of the next 63 frames; a DP picks at
  most N_k = 1 + floor((n − 1)/k) calls (frame 1 always, every gap ≤ 4k)
  with the least total box error; the unchanged LK tracker then runs that
  schedule and TrackEval scores it. Between calls the LK tracker reports
  exactly the last call's detections moved by the LK box step (sdb/track.py,
  carrier "lk"), so the table gives each schedule's total box error exactly;
  identities are not in the table. Ties: fewest calls, then the earliest
  previous call.
- Comparators: LK at fixed stride 8, 12 and 16, all phases, same
  torchvision Faster R-CNN R50-FPN v2 cache and code. The oracle never has
  more calls than any stride phase of its sequence (at 1 in 12, an
  exploratory 91.1 calls per sequence against an exploratory 91.41 for the
  phase mean).
- `scripts/d22_oracle.sh` computed every part twice (tables, stride arms,
  oracle arms); A and B were byte-identical.
- A separate agent recomputed the 1 in 12 gain and its CI from the two raw
  CSVs with its own script; it agreed to every digit.

## Results (HOTA, mean over 20 sequences; paired bootstrap 95% CI over sequences, 10,000 resamples, seed 20261207)
From `.venv/bin/python -m sdb.oracle_report results/d22_stride_dev.csv
results/d22_oracle_dev.csv results/d22_oracle_summary.csv --out
results/d22_table.csv`:

| Budget | Stride, mean of phases | Best phase per sequence (GT-chosen) | Oracle | Oracle − phase mean | Oracle − best phase |
|---|---|---|---|---|---|
| 1 in 8 | an exploratory 27.50 | an exploratory 29.21 | an exploratory 30.24 | an exploratory +2.75 [2.08, 3.48] | an exploratory +1.04 [0.45, 1.67] |
| 1 in 12 | an exploratory 26.15 | an exploratory 28.26 | an exploratory 29.28 | an exploratory +3.12 [2.16, 4.15] | an exploratory +1.01 [−0.004, 1.93] |
| 1 in 16 | an exploratory 25.08 | an exploratory 27.32 | an exploratory 27.67 | an exploratory +2.59 [2.04, 3.17] | an exploratory +0.34 [−0.67, 1.22] |

At 1 in 12 (phase-mean stride → oracle): DetA an exploratory 49.09 → an
exploratory 54.02, AssA an exploratory 14.99 → an exploratory 16.86, mean
IDSW an exploratory 158.9 → an exploratory 153.4.

## Decision (owner's rule, at 1 in 12)
The CI lower bound of oracle − phase-mean stride, an exploratory 2.16, is
at least +1.0, so the rule reopens the call-timing line (Ruling 2026-12-08
"Goal 16 outcome …").

## What the number does and does not measure (results critique)
- The oracle is the GT-selected best of a large family of schedules,
  scored on the same GT. Phase alone moves HOTA a lot: the per-sequence SD
  of HOTA over the 12 phases of stride 12 averages an exploratory 1.317.
- Most of the gain at 1 in 12 is choosing one of the 12 phase offsets with
  GT (best phase − phase mean, an exploratory +2.11 of the exploratory
  +3.12), which carries no information on when to call. Over the best
  phase the oracle adds an exploratory +1.01, with a CI lower bound of an
  exploratory −0.004; at 1 in 16, an exploratory +0.34 with a CI that
  spans 0.
- The oracle's call frames have lower own-detection error than the
  stride's (at 1 in 12, mean own-detection error an exploratory 0.1691 at
  oracle call frames, an exploratory 0.2014 at stride phase-0 call frames,
  an exploratory 0.2025 over all frames), a signal only GT gives, which may
  account for part of the gain; how much was not measured. The oracle's
  phase choice and call frames both use GT, which a policy without GT does
  not have.
- The gain is mostly detection (DetA, an exploratory +4.93) rather than
  association (AssA, an exploratory +1.86); IDSW was lower than the phase
  mean on an exploratory 14 of 20 sequences at 1 in 12.
- The owner's Ruling therefore takes the oracle − best-phase contrast
  (about +1 HOTA at 1 in 12, an exploratory +1.01, CI lower bound near 0)
  as the ceiling for any future call-policy Goal. No Goal is opened for it
  now.

Per-sequence counts, the phase SD and the own-detection errors are printed
by `.venv/bin/python research/diagnostics/d22_contrasts.py` (at 1 in 12 the
oracle is above the phase mean on an exploratory 19 of 20 sequences).

## Scope
These 20 DanceTrack train1 sequences, the torchvision Faster R-CNN cache,
the LK carrier, budgets 1 in 8, 12 and 16. The DP minimises box error and
ignores identities, so an identity-aware oracle could find more; the
oracle's gain says nothing about what a schedule without GT reaches.
Nothing transfers to the D10 carrier, other detectors or other data
without a new run.
