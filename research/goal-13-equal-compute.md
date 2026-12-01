# Goal Note: The D10 light carrier at stride 12 vs LK at stride 4, about the same detector time (gates on DanceTrack val)

Date: 2026-12-01 · Status: closed negative within the tested scope, 2026-12-01 (Ledger Goal-closed; D19: G-0045 HOTA failed and G-0046 IDSW passed on DanceTrack val, third use, single pre-fixed run; on the DanceTrack val caches D10 spent more detector time per frame than LK at stride 4; outcome note research/designs/2026-12-01-equal-time-d10-vs-lk4.outcome.md)

Commit this note and record a `Goal-opened` Ledger entry before the
first direction under it (spec §4.6, ADR-0006). The numbers below are
fixed at commit time; changing them is a human Ruling in the Ledger.

## Question
At about the same detector time per frame, is it better to spend it on a
light detector between expensive calls or on more expensive calls? The
D10 carrier (configs/d10_attempt01.json: LK tracks re-anchored to the
MobileNetV3-Large-FPN light detector on every non-call frame, with the
ambiguity veto) with the torchvision Faster R-CNN R50-FPN v2 detector
(COCO person) at a fixed stride of 12 (all 12 phases) is compared with
the LK tracker and the same expensive detector at a fixed stride of 4 (all
4 phases). Both arms are fixed in advance; nothing is tuned.

## What counts as an answer
- Positive: both pre-committed gates pass on DanceTrack val (25
  sequences); per sequence, 12-phase mean D10 − 4-phase mean LK stride 4:
  - HOTA: lower bound of the paired bootstrap 95% CI of the mean
    difference > 0 (seed 20261125);
  - IDSW: mean difference ≤ 0.
  Detector time per frame of both arms (the G-0044 definition from the
  DanceTrack val caches), MOTA, DetA and AssA are reported, not gated.
- Negative: a gate fails. Scope: these detectors, these two fixed
  configurations, DanceTrack val, strides 12 and 4.

## Data
- No dev iteration. Grounding used SportsMOT train (dev) only.
- Gate: DanceTrack val, 25 sequences, caches runs/dets/val and
  runs/dets_light/val (data_manifest/README.md). Third use of the split:
  G-0015 (Goal 05) and G-0017 (Goal 06) used it, with LK at strides 8 and
  12, the D7 policy and the D9 light carrier (configs/d9_attempt01.json,
  without the ambiguity veto). Neither the D10 configuration nor LK at
  stride 4 has run on it.
- DanceTrack (dancers in similar clothes) is a different domain from
  SportsMOT, where D10 was developed.

## Prior evidence
- D10 against LK stride 8 on SportsMOT val (Goal 07): G-0018 passed (HOTA
  CI lower bound −0.15093653766785042 > −1), G-0019 passed (IDSW
  −3.7425925925925925 ≤ 0).
- D9 (the light carrier without D10's veto) against LK stride 8 on
  DanceTrack val (Goal 06): G-0017 passed (HOTA CI lower bound
  −0.9691300907283805 > −1), by a margin the critique found inside noise.
- Equal detector time (dev, exploratory;
  `.venv/bin/python research/diagnostics/g13_equal_time_stride.py`, output
  research/diagnostics/g13_equal_time_stride_output.txt): on SportsMOT
  train, D10 at stride 12 an exploratory 16.604 ms per frame and LK at
  stride 4 an exploratory 16.562 ms; LK at stride 3 an exploratory
  22.036 ms and at stride 5 an exploratory 13.277 ms. The same model gives
  LK stride 8 an exploratory 8.350 ms, the value proxy-d18 printed for it
  in Goal 12.
- `sdb/run_schedules.py` supports strides 8, 12 and 16 only; stride 4
  needs a small code change.

## Risks
- On DanceTrack val the two arms' detector times will differ from the dev
  ratio; the time is reported, not gated, so a pass does not show equal
  time there.
- D9's result on this split is known and D10 is close to it; the LK side
  at stride 4 is not.
- Cached per-frame timings from one machine at batch 1; the LK step's and
  the snap's CPU time are not counted.

## Stop rules
- Max directions K: 1
- Concept review every M consecutive negative directions: 3
- Resource budget: no dev attempts (both arms fixed); calendar time to
  2026-12-05.

At each concept review the human chooses: continue (the next direction
names which negatives it is designed around), revise the concept (close
this Goal, open a new one), or refuted (close this Goal as negative
within the tested scope).

## Directions
<Appended as they open. Each line: date · Design Note path · outcome.>
- 2026-12-01 · research/designs/2026-12-01-equal-time-d10-vs-lk4.md · closed negative 2026-12-01 (D19; single pre-fixed run on DanceTrack val: G-0045 HOTA failed, G-0046 IDSW passed; on the DanceTrack val caches D10 spent more detector time per frame than LK at stride 4)
