# Goal Note: Goal 19: is the Goal 18 failure on PersonPath22 a matter of setup (light-detector threshold, box type)?

Date: 2026-12-10 · Status: closed negative (2026-12-18)

Commit this note and record a `Goal-opened` Ledger entry before the
first direction under it (spec §4.6, ADR-0006). The numbers below are
fixed at commit time; changing them is a human Ruling in the Ledger.

## Question
In Goal 18, D10 at stride 12 failed non-inferiority to LK at stride 8 on
40 PersonPath22 videos with every setting carried over from DanceTrack.
Two settings were never checked there: the D10 light detector's score
threshold (0.5) and the box type of the ground truth (amodal). Does D10
at stride 12 keep HOTA within one point of LK at stride 8 on 40 new
PersonPath22 videos when its light threshold is pinned on PersonPath22
dev videos, scored against amodal boxes and, separately, against visible
boxes; and does the pinned threshold itself raise D10's HOTA over 0.5?

## What counts as an answer
- Positive: the pre-committed gates pass on the 40 new videos (per video,
  paired bootstrap 95% CI over videos, 10,000 resamples, fixed seed):
  HOTA CI lower bound of 12-phase-mean D10 stride 12 (pinned threshold) −
  8-phase-mean LK stride 8 > −1 against amodal boxes, and the same against
  visible boxes; HOTA CI lower bound of D10 stride 12 (pinned) − D10
  stride 12 at 0.5 > 0 against amodal boxes (withdrawn before the gate run
  if the pin is 0.5).
- Negative: a gate fails. Scope: RT-DETR R50 at 0.6, D10 with only its
  light threshold changed, these 40 PersonPath22 videos, key-frame HOTA.
- A mixed result is reported as such: e.g. visible passes and amodal fails
  points at the box type, the threshold gate at the threshold.

## Data
- Dev: 20 PersonPath22 videos at positions 40–59 of the D24 sample order
  (seed 20261209); used only to pin the threshold.
- Gate: 40 PersonPath22 videos, the next eligible positions from 63 on
  (60–62 were read or run during D24's implementation checks), none of
  them run or scored before; names and checksums recorded before the gates.
- Not reused: the 40 videos of Goal 18.

## Prior evidence
- Goal 18 (D24): G-0053 failed (−1.2890883621317648 > −1 not met), G-0054
  and G-0055 passed; at equal expensive calls D10 added no detectable HOTA
  over LK (Ledger 2026-12-10 · Ruling · D24 claims: accept the critic's
  conditions).

## Stop rules
- Max directions K: 1
- Concept review every M consecutive negative directions: 3
- Resource budget: 8 GPU-hours; calendar time to 2026-12-14. Past either
  with runs unfinished, nothing more runs until the owner's Ruling.

At each concept review the human chooses: continue (the next direction
names which negatives it is designed around), revise the concept (close
this Goal, open a new one), or refuted (close this Goal as negative
within the tested scope).

## Directions
<Appended as they open. Each line: date · Design Note path · outcome.>
- 2026-12-10 · research/designs/2026-12-10-d25-personpath22-threshold-visible.md · negative within the tested scope: G-0056 (HOTA CI lower of D10 stride 12 at 0.3 − LK stride 8, amodal) -1.5000756680514542, bar > −1, failed; G-0057 (the same, visible boxes) -1.676553822783772, bar > −1, failed; G-0058 (HOTA CI lower of D10 at 0.3 − at 0.5) -0.03046571591371338, bar > 0, failed; non-inferiority within 1 HOTA point not shown, D10 stride 12 worse than LK stride 8 (CIs exclude 0); 0.3 (best of 5 in 0.3–0.7 on 20 dev videos) not shown better than 0.5; runs after the calendar limit accepted by the owner; outcome research/designs/2026-12-10-d25-personpath22-threshold-visible.outcome.md
