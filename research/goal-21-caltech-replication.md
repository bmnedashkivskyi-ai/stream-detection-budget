# Goal Note: Goal 21: does the D10 result hold on a further, unused real dataset (Caltech Pedestrians)?

Date: 2026-12-23 · Status: closed negative (2026-12-23)

Commit this note and record a `Goal-opened` Ledger entry before the
first direction under it (spec §4.6, ADR-0006). The numbers below are
fixed at commit time; changing them is a human Ruling in the Ledger.

## Question
D10 at stride 12 kept HOTA within one point of LK at stride 8 on
DanceTrack (Goals 14 and 17) and on synthetic MOTSynth (Goal 20), but not
on real PersonPath22 videos (Goals 18 and 19). With every setting fixed
as in Goals 18 and 20 (RT-DETR R50 at 0.6, D10 unchanged), does D10 at
stride 12 keep HOTA within one point of LK at stride 8 on 40 real Caltech
Pedestrians videos that no part of the study has used, scored on every
frame; and do the identity-switch and LK stride 8 → 12 results of
Goals 17, 18 and 20 hold there?

## What counts as an answer
- Positive: the pre-committed gates pass on the 40 videos (per video,
  paired bootstrap 95% CI over videos, 10,000 resamples, fixed seed):
  HOTA CI lower bound of 12-phase-mean D10 stride 12 − 8-phase-mean LK
  stride 8 > −1; mean IDSW difference of the same arms ≤ 0; HOTA CI lower
  bound of LK stride 8 − LK stride 12 > 0.
- Negative: the first gate fails. Scope: RT-DETR R50 at 0.6, D10
  unchanged, these 40 Caltech videos (first 900 frames each).
- A mixed result is reported as such.

## Data
- Caltech Pedestrians (real; camera in a moving car; 137 videos of
  568–2,175 frames at 30 fps, 640×480, every frame annotated with ids;
  CC BY 4.0, CaltechDATA record f6rph-90m20), never used in this study.
  40 videos by a seeded sample, among those that pass the density rule
  OC-197, drawn before any run; the first 900 frames (30 s) of each;
  names and checksums recorded before the gates.
- No dev data: every setting comes from Goals 18 and 20.

## Prior evidence
- Goal 17 (D23): G-0050..G-0052 passed on DanceTrack train2.
- Goal 18 (D24): G-0053 failed, G-0054 and G-0055 passed on 40
  PersonPath22 videos; Goal 19 (D25): the light threshold and the box type
  did not change that.
- Goal 20 (D26): G-0059..G-0061 passed on 40 MOTSynth videos (Ledger
  2026-12-19 · Goal-closed · Goal 20).

## Stop rules
- Max directions K: 1
- Concept review every M consecutive negative directions: 3
- Resource budget: 8 GPU-hours; calendar time to 2026-12-30. Past either
  with runs unfinished, nothing more runs until the owner's Ruling.

At each concept review the human chooses: continue (the next direction
names which negatives it is designed around), revise the concept (close
this Goal, open a new one), or refuted (close this Goal as negative
within the tested scope).

## Directions
<Appended as they open. Each line: date · Design Note path · outcome.>
- 2026-12-23 · research/designs/2026-12-23-d27-caltech-replication.md · negative within the tested scope: G-0062 (HOTA CI lower of D10 stride 12 − LK stride 8) -2.126217297393028, bar > −1, failed; G-0063 (mean IDSW difference of the same arms) 0.015625000000000076, bar ≤ 0, failed (noise-level; no IDSW difference shown); G-0064 (HOTA CI lower of LK stride 8 − LK stride 12) 0.536069418364271, bar > 0, passed; D10 stride 12 more than 1 HOTA point below LK stride 8 on 40 Caltech videos (first 900 frames, one-frame shift in five recording sets); the −1 bar passed on 1 of 3 external datasets (the synthetic one); outcome research/designs/2026-12-23-d27-caltech-replication.outcome.md
