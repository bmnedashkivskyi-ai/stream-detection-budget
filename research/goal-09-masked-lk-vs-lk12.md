# Goal Note: Background-masked LK vs plain LK at the same fixed stride 12 (SportsMOT)

Date: 2026-11-17 · Status: closed positive within the tested scope, 2026-11-18 (Ledger Goal-closed; D14 passed G-0029, G-0030 and G-0031 on SportsMOT val, second use; outcome note research/designs/2026-11-17-masked-lk-vs-lk12.outcome.md)

Commit this note and record a `Goal-opened` Ledger entry before the
first direction under it (spec §4.6, ADR-0006). The numbers below are
fixed at commit time; changing them is a human Ruling in the Ledger.

## Question
With the expensive detector at the same fixed stride of 12 (the same
calls), does the LK tracker whose step drops grid points that move like the
background outside the track boxes (D13's carrier "lkb", configuration
configs/d13_attempt01.json) carry boxes better than the plain LK tracker of
`sdb/track.py`? The setup is the torchvision Faster R-CNN R50-FPN v2
detector (COCO person), all 12 phases of stride 12 for both arms. It is a
carrier comparison at equal calls, not a call-savings question.

## What counts as an answer
- Positive: the direction passes all three pre-committed gates on
  SportsMOT val, per-sequence difference (12-phase mean lkb − 12-phase
  mean LK): HOTA, lower bound of the 95% paired bootstrap CI > 0; mean MOTA
  difference > 0; mean IDSW difference ≤ 0. DetA is reported, not gated.
- Negative: a gate fails, or the direction closes without passing. Scope:
  this detector, this one configuration, SportsMOT val, stride 12.

## Data
- Dev: SportsMOT train (45 sequences). No new dev run: the configuration
  is fixed from D13's dev attempts (best of 2).
- Gate: SportsMOT val (45 sequences), second use (first: G-0018, G-0019;
  Goal 08 did not use it). No LK stride-12 val arm exists yet; both arms
  are run on val, each twice (A == B).

## Prior evidence
- D13 (Goal 08, direction 2) closed negative on the dev pin rule against
  LK stride 8 after 2 of 10 dev attempts, with no gate evaluated and no val
  run (research/designs/2026-11-16-background-masked-lk.outcome.md, claim
  audit clear; Ledger 2026-11-17 "Goal 08 negative within the tested
  scope").
- research/diagnostics/goal09_dev_vs_lk12_output.txt (script
  research/diagnostics/goal09_dev_vs_lk12.py): D13 attempt 01 (the best of
  2 D13 dev attempts) against LK stride 12, 45 SportsMOT train sequences,
  12-phase means, bootstrap seed 20261117: HOTA mean difference an
  exploratory +0.66 (95% CI an exploratory [+0.40, +0.92], higher on an exploratory 32 of
  45); MOTA an exploratory +2.32 (CI an exploratory [+1.36, +3.34], higher
  on an exploratory 27 of 45); IDSW an exploratory −13.75 (CI an exploratory [−19.96,
  −8.15], fewer on an exploratory 31 of 45). The configuration was chosen on these
  sequences, so the dev numbers are optimistic.
- D13 attempt 02 (bg_tol 0.5) on the same sequences also had exploratory
  mean per-sequence differences against LK stride 12 of higher HOTA and
  MOTA and fewer IDSW (12-phase means; D13 outcome note).

## Stop rules
- Max directions K: 1
- Concept review every M consecutive negative directions: 3
- Resource budget: no GPU (the carrier runs on CPU) and calendar time
  to 2026-11-21

At each concept review the human chooses: continue (the next direction
names which negatives it is designed around), revise the concept (close
this Goal, open a new one), or refuted (close this Goal as negative
within the tested scope).

## Directions
<Appended as they open. Each line: date · Design Note path · outcome.>
- 2026-11-17 · research/designs/2026-11-17-masked-lk-vs-lk12.md · closed positive within its scope 2026-11-18 (D14; G-0029, G-0030 and G-0031 passed; configuration best of 2 on SportsMOT train)
