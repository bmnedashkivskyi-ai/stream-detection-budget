# Goal Note: Goal 18: independent replication of Goal 17 on PersonPath22

Date: 2026-12-09 · Status: closed negative within the tested scope, 2026-12-10 (D24: G-0053 failed, G-0054 and G-0055 passed, a partial pass, on 40 PersonPath22 videos, RT-DETR R50 at threshold 0.6 pinned as best of 5 on DanceTrack train1, one run; outcome note research/designs/2026-12-09-d24-personpath22-replication.outcome.md)

Commit this note and record a `Goal-opened` Ledger entry before the
first direction under it (spec §4.6, ADR-0006). The numbers below are
fixed at commit time; changing them is a human Ruling in the Ledger.

## Question
Does the Goal 17 result hold on data that no part of this project has
used? The Goal 17 configuration is fixed and not tuned: RT-DETR R50
(PekingU/rtdetr_r50vd, COCO-only weights) at score threshold 0.6 (pinned
on DanceTrack train1), the D10 light carrier (configs/d10_attempt01.json,
unchanged, MobileNetV3-Large-FPN light detector) at stride 12, LK at
strides 8 and 12, on 40 PersonPath22 videos chosen at random with a fixed
seed before any run.

## What counts as an answer
- Positive: three pre-committed gates pass on the 40 videos, per video,
  paired bootstrap 95% CI over videos, 10,000 resamples, fixed seed:
  HOTA CI lower bound of 12-phase-mean D10 stride 12 − 8-phase-mean LK
  stride 8 > −1; mean IDSW difference of the same arms ≤ 0; HOTA CI lower
  bound of 8-phase-mean LK stride 8 − 12-phase-mean LK stride 12 > 0.
- Negative: a gate fails. Scope: this detector, threshold and D10
  configuration, these 40 PersonPath22 videos.

## Data
- No dev iteration: every setting comes from Goal 17.
- Gate: PersonPath22 (Amazon, CC BY-NC 4.0 annotations), never
  downloaded in this project; 40 redistributable videos chosen by a seeded
  random sample from the sorted list before any detector, tracker or
  metric runs; list and checksums recorded in data_manifest/README.md
  before the gates are committed.

## Prior evidence
- Goal 17 (D23): G-0050, G-0051, G-0052 passed on DanceTrack train2, its
  second gate use, a weak replication of Goal 14 on the same sequences
  (Ledger 2026-12-09 · Ruling · D23 claims: accept the critic's conditions).

## Stop rules
- Max directions K: 1
- Concept review every M consecutive negative directions: 3
- Resource budget: 4 GPU-hours; calendar time to 2026-12-13. Past either
  with runs unfinished, nothing more runs until the owner's Ruling.

At each concept review the human chooses: continue (the next direction
names which negatives it is designed around), revise the concept (close
this Goal, open a new one), or refuted (close this Goal as negative
within the tested scope).

## Directions
<Appended as they open. Each line: date · Design Note path · outcome.>
- 2026-12-09 · research/designs/2026-12-09-d24-personpath22-replication.md · negative within the tested scope: G-0053 (HOTA CI lower of D10 stride 12 − LK stride 8) -1.2890883621317648, bar > −1, failed; G-0054 (mean IDSW difference) -3.693749999999999 ≤ 0, passed; G-0055 (HOTA CI lower of LK stride 8 − LK stride 12) 0.6342555687073314 > 0, passed; non-inferiority within 1 HOTA point not shown, D10 stride 12 worse than LK stride 8 (CI excludes 0); fewer counted switches, not better association; at equal expensive calls the light carrier added no detectable HOTA over LK; threshold best of 5 on train1; outcome research/designs/2026-12-09-d24-personpath22-replication.outcome.md
