# Goal Note: End-to-end time per frame of D10 at stride 12 vs LK at stride 8 (live pipeline, DanceTrack train2 frames)

Date: 2026-12-03 · Status: closed negative 2026-12-04 (within the tested scope)

Commit this note and record a `Goal-opened` Ledger entry before the
first direction under it (spec §4.6, ADR-0006). The numbers below are
fixed at commit time; changing them is a human Ruling in the Ledger.

## Question
Every cost statement so far counts cached detector time only, from separate
cache runs; the LK-step flow_ms in the timing files is not part of any
reported cost. Does the D10 carrier
(configs/d10_attempt01.json) at a fixed stride of 12 take less wall-clock
time per frame than the LK tracker at a fixed stride of 8, when the whole
pipeline runs live in one process: frame decode, the torchvision Faster
R-CNN R50-FPN v2 detector on call frames and, for D10, the
MobileNetV3-Large-FPN light detector on the other frames (GPU, batch 1),
and the tracker with its LK step and box snap (CPU)? Both configurations
are the ones of Goals 07 and 14; nothing is tuned.

## What counts as an answer
- Positive: the gate, to be committed before any timing run, passes: per DanceTrack train2 sequence
  (20), end-to-end ms per frame of D10 minus that of LK stride 8; upper
  bound of the paired bootstrap 95% CI of the mean difference < 0.
- Negative: it fails. Scope: this machine (RTX 4070 Ti, WSL2), batch 1,
  one process, these two configurations, phase 0 of each stride.
- LK at strides 4 and 12 and every-frame detection are timed the same way
  and reported, not gated.

## Data
- Timing uses the frames of DanceTrack train2 (20 sequences) and no labels;
  no tracking metric is computed. train2's labels were used once (Goal 14);
  this Goal does not use them.
- A harness check on 2 DanceTrack train1 dev sequences is allowed before
  the gate run; it times nothing that is reported.

## Prior evidence
- Cached detector time per frame on the DanceTrack train2 caches, by the
  definition of the report's Section 3.4 (paper/table_levels.csv, from
  `.venv/bin/python paper/make_levels.py`): D10 at stride 12 14.45 ms,
  LK at stride 8 5.39 ms. These come from separate cache runs and are not
  a controlled measurement; carrier CPU time is not in them.
- D10's timing file on train2 (results/d20_train2_d10.csv.timing.json)
  holds flow_ms for the LK step only, not the snap; LK at stride 8 has no
  timing file.

## Risks
- The cached detector times already favour LK at stride 8; the gate may
  fail, and the answer is then negative.
- Wall-clock time varies between repeats (GPU clocks, other load on the
  host); the design repeats each timed arm and fixes the order.

## Stop rules
- Max directions K: 1
- Concept review every M consecutive negative directions: 3
- Resource budget: no algorithm tuning; calendar time to 2026-12-08.

At each concept review the human chooses: continue (the next direction
names which negatives it is designed around), revise the concept (close
this Goal, open a new one), or refuted (close this Goal as negative
within the tested scope).

## Directions
<Appended as they open. Each line: date · Design Note path · outcome.>
- 2026-12-03 · research/designs/2026-12-03-d21-end-to-end-time.md · negative (G-0049 failed; outcome research/designs/2026-12-03-d21-end-to-end-time.outcome.md)
