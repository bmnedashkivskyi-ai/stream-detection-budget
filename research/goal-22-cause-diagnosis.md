# Goal Note: Goal 22: why did D10 pass on MOTSynth and fail on PersonPath22 and Caltech Pedestrians?

Date: 2026-12-25 · Status: closed (2026-12-27), exploratory; rule outcome "sufficient" on both failing sets; the light-box penalty is the same on the three sets within noise, so it does not explain the dataset contrast

Commit this note and record a `Goal-opened` Ledger entry before the
first direction under it (spec §4.6, ADR-0006). The numbers below are
fixed at commit time; changing them is a human Ruling in the Ledger.

## Question
With RT-DETR R50 at 0.6 and D10 unchanged, D10 at stride 12 kept HOTA
within one point of LK at stride 8 on 40 MOTSynth videos (Goal 20) but
not on 40 PersonPath22 videos (Goal 18) or 40 Caltech Pedestrians videos
(Goal 21). Is the light detector's quality on these datasets the cause:
if D10's light boxes are replaced by RT-DETR's boxes, does D10 at stride
12 come within one point of LK at stride 8 on PersonPath22 and Caltech?
And how do the two detectors' recall and precision against the ground
truth, by pedestrian height, differ between the three datasets?

## What counts as an answer
Exploratory: every video of the three sets has already been used by a
gate, so no gate can be committed on them (reuse rule, §3.3 of the
report). The answer is decided by a rule fixed in the Design Note before
any run, as in Goal 16. Its outcomes per failing dataset: light-detector
quality sufficient, partial, or not shown.

## Data
- The 40 MOTSynth videos of Goal 20 (control), the 40 PersonPath22
  videos of Goal 18 and the 40 Caltech Pedestrians videos of Goal 21,
  with their existing frames, ground truth, detector caches and LK and
  D10 results; scoring as in those Goals.
- No new data, no dev data.

## Prior evidence
- Goal 18 (D24): G-0053 failed; Goal 19 (D25): the light threshold
  (0.3–0.7) and visible boxes did not change it.
- Goal 20 (D26): G-0059..G-0061 passed.
- Goal 21 (D27): G-0062 failed (whole CI below −1); at equal stride D10
  was 0.99 HOTA below LK at stride 12.

## Stop rules
- Max directions K: 1
- Concept review every M consecutive negative directions: 3
- Resource budget: 0 GPU-hours, 12 CPU-hours; calendar time to
  2027-01-08. Past either with runs unfinished, nothing more runs until
  the owner's Ruling.

At each concept review the human chooses: continue (the next direction
names which negatives it is designed around), revise the concept (close
this Goal, open a new one), or refuted (close this Goal as negative
within the tested scope).

## Directions
<Appended as they open. Each line: date · Design Note path · outcome.>
- 2026-12-27 · research/designs/2026-12-25-d28-light-detector-cause.md · "sufficient" by the exploratory rule OC-205 on PersonPath22 (S +2.256 [1.892, 2.665], G +1.409 [0.949, 1.953]) and Caltech (S +1.663 [1.287, 2.049], G −0.055 [−0.227, 0.130]); the light-box penalty S equal across the three sets within noise, so it does not explain the dataset contrast, which post hoc follows LK's loss from every frame to stride 8; outcome research/designs/2026-12-25-d28-light-detector-cause.outcome.md
