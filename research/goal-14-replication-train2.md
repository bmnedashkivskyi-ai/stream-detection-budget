# Goal Note: Fresh-data replication of Goal 07 (D10 at stride 12 vs LK at stride 8) on DanceTrack train2

Date: 2026-12-02 · Status: closed positive within the tested scope, 2026-12-02 (Ledger Goal-closed; D20: G-0047 and G-0048 passed on DanceTrack train2, first use, single pre-fixed run; outcome note research/designs/2026-12-02-d20-replication-train2.outcome.md)

Commit this note and record a `Goal-opened` Ledger entry before the
first direction under it (spec §4.6, ADR-0006). The numbers below are
fixed at commit time; changing them is a human Ruling in the Ledger.

## Question
Does the one comparison that passed its gates in Goal 07 hold on data that
no part of this project has used? The D10 carrier (configs/d10_attempt01.json:
LK tracks re-anchored to the MobileNetV3-Large-FPN light detector on every
non-call frame, with the ambiguity veto) with the torchvision Faster R-CNN
R50-FPN v2 detector (COCO person) at a fixed stride of 12 (all 12 phases) is
compared with the LK tracker and the same expensive detector at a fixed
stride of 8 (all 8 phases), on DanceTrack train2. Both arms are fixed in
advance; nothing is tuned.

## What counts as an answer
- Positive: both pre-committed gates pass on DanceTrack train2 (every
  sequence of train2.zip); per sequence, 12-phase mean D10 − 8-phase mean
  LK stride 8:
  - HOTA: lower bound of the paired bootstrap 95% CI of the mean
    difference > −1 (the G-0018 bar);
  - IDSW: mean difference ≤ 0 (the G-0019 bar).
  Expensive calls, MOTA, DetA and AssA are reported, not gated.
- Negative: a gate fails. Scope: these detectors, these two fixed
  configurations, DanceTrack train2, strides 12 and 8.

## Data
- No dev iteration.
- Gate: DanceTrack train2 (train2.zip from the DanceTrack Hugging Face
  dataset, annotations CC BY 4.0, videos for non-commercial research
  only). It has never been downloaded in this project; no detector,
  carrier or metric has run on it. Its sequence list and checksum are
  recorded in data_manifest/README.md at download, before the gates are
  committed; the caches follow the gates.
- DanceTrack train1 (all 20 sequences: dev and D6 training) and DanceTrack
  val (three gate uses) are spent and not used here.
- DanceTrack (dancers in similar clothes) is a different domain from
  SportsMOT, where Goal 07 was gated, so a pass is a replication across
  domains, not on the same domain.

## Prior evidence
- Goal 07, D10 against LK stride 8 on SportsMOT val: G-0018 passed (HOTA
  CI lower bound −0.15093653766785042 > −1), G-0019 passed (IDSW
  −3.7425925925925925 ≤ 0).
- Both arms have run on DanceTrack val in other Goals (LK stride 8 in
  results/d7_val_gate.csv, D10 in results/d19_val_d10.csv). That split is
  spent; their comparison there is not evidence for this Goal and was not
  computed for it.

## Risks
- DanceTrack was where D9, the light carrier without D10's veto, met the
  non-inferiority bar against LK stride 8 only by a margin inside noise
  (G-0017, Goal 06); D10 may do the same or fail.
- Twenty sequences (if train2 has twenty) give a wider CI than the 45 of
  SportsMOT val.

## Stop rules
- Max directions K: 1
- Concept review every M consecutive negative directions: 3
- Resource budget: no dev attempts (both arms fixed); calendar time to
  2026-12-06.

At each concept review the human chooses: continue (the next direction
names which negatives it is designed around), revise the concept (close
this Goal, open a new one), or refuted (close this Goal as negative
within the tested scope).

## Directions
<Appended as they open. Each line: date · Design Note path · outcome.>
- 2026-12-02 · research/designs/2026-12-02-d20-replication-train2.md · positive within the tested scope (G-0047, G-0048 passed; outcome research/designs/2026-12-02-d20-replication-train2.outcome.md)
