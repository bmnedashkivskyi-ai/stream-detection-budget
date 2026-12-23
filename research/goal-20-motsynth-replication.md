# Goal Note: Goal 20: does the D10 result hold on a third, unused dataset (MOTSynth)?

Date: 2026-12-18 · Status: closed positive (2026-12-19)

Commit this note and record a `Goal-opened` Ledger entry before the
first direction under it (spec §4.6, ADR-0006). The numbers below are
fixed at commit time; changing them is a human Ruling in the Ledger.

## Question
D10 at stride 12 kept HOTA within one point of LK at stride 8 on
DanceTrack (Goals 14 and 17) but not on PersonPath22 (Goals 18 and 19).
With every setting fixed as in Goal 18 (RT-DETR R50 at 0.6, D10
unchanged), does D10 at stride 12 keep HOTA within one point of LK at
stride 8 on 40 MOTSynth videos that no part of the study has used, scored
on every frame; and do the identity-switch and LK stride 8 → 12 results
of Goals 17 and 18 hold there?

## What counts as an answer
- Positive: the pre-committed gates pass on the 40 videos (per video,
  paired bootstrap 95% CI over videos, 10,000 resamples, fixed seed):
  HOTA CI lower bound of 12-phase-mean D10 stride 12 − 8-phase-mean LK
  stride 8 > −1; mean IDSW difference of the same arms ≤ 0; HOTA CI lower
  bound of LK stride 8 − LK stride 12 > 0.
- Negative: the first gate fails. Scope: RT-DETR R50 at 0.6, D10
  unchanged, these 40 synthetic MOTSynth videos (first 900 frames each).
- A mixed result is reported as such.

## Data
- MOTSynth (synthetic, GTA V; 764 videos of 1,800 frames at 20 fps,
  1920×1080, every frame annotated; CC BY-NC-SA 3.0), never used in this
  study. 40 videos by a seeded sample drawn before any run, the first 900
  frames (45 s) of each; names and checksums recorded before the gates.
- No dev data: every setting comes from Goal 18.

## Prior evidence
- Goal 17 (D23): G-0050..G-0052 passed on DanceTrack train2.
- Goal 18 (D24): G-0053 failed, G-0054 and G-0055 passed on 40
  PersonPath22 videos; Goal 19 (D25): the light threshold and the box type
  did not change that (Ledger 2026-12-18 · Goal-closed · Goal 19).

## Stop rules
- Max directions K: 1
- Concept review every M consecutive negative directions: 3
- Resource budget: 8 GPU-hours; calendar time to 2026-12-23. Past either
  with runs unfinished, nothing more runs until the owner's Ruling.

At each concept review the human chooses: continue (the next direction
names which negatives it is designed around), revise the concept (close
this Goal, open a new one), or refuted (close this Goal as negative
within the tested scope).

## Directions
<Appended as they open. Each line: date · Design Note path · outcome.>
- 2026-12-18 · research/designs/2026-12-18-d26-motsynth-replication.md · positive within the tested scope: G-0059 (HOTA CI lower of D10 stride 12 − LK stride 8) 0.12065203203758292, bar > −1, passed; G-0060 (mean IDSW difference of the same arms) -17.715625, bar ≤ 0, passed; G-0061 (HOTA CI lower of LK stride 8 − LK stride 12) 1.1746081622904796, bar > 0, passed; D10 stride 12 within 1 HOTA point of LK stride 8 on 40 MOTSynth videos (first 900 frames), "better" only with the caveat of a lower bound just above 0; the −1 bar passed on 1 of 2 external datasets (the synthetic one); fewer RT-DETR calls, not less compute; fewer counted identity switches and higher AssA, not better tracking overall (MOTA lower); outcome research/designs/2026-12-18-d26-motsynth-replication.outcome.md
