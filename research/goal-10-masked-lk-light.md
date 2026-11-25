# Goal Note: Background-masked LK under the D10 light-detector carrier vs the D10 carrier alone at fixed stride 12 (SportsMOT)

Date: 2026-11-24 · Status: closed negative within the tested scope, 2026-11-25 (Ledger Goal-closed; D15 failed G-0032, passed G-0033 and G-0034 on SportsMOT val, third use; outcome note research/designs/2026-11-24-masked-lk-light.outcome.md)

Commit this note and record a `Goal-opened` Ledger entry before the
first direction under it (spec §4.6, ADR-0006). The numbers below are
fixed at commit time; changing them is a human Ruling in the Ledger.

## Question
With the expensive detector at the same fixed stride of 12 (the same
calls), does the D10 carrier (ambiguity-gated re-anchoring of tracks to a
light detector, configs/d10_attempt01.json) carry boxes better when its LK
step between calls is D13's background-masked LK step (carrier "lkb")
instead of the plain LK step? The setup is the torchvision Faster R-CNN
R50-FPN v2 detector (COCO person) and the MobileNetV3-Large-FPN light
detector (COCO person), all 12 phases of stride 12 for both arms. It is a
carrier comparison at equal calls, not a call-savings question.

## What counts as an answer
- Positive: the direction passes all three pre-committed gates on
  SportsMOT val, per-sequence difference (12-phase mean combined carrier −
  12-phase mean D10 carrier): HOTA, lower bound of the 95% paired bootstrap
  CI > 0; mean MOTA difference > 0; mean IDSW difference ≤ 0. DetA is
  reported, not gated.
- Negative: a gate fails, or the direction closes without passing. Scope:
  these detectors, the configuration pinned on dev, SportsMOT val,
  stride 12.

## Data
- Dev: SportsMOT train (45 sequences), with the R50 cache
  runs/dets/sportsmot_train and the light cache runs/dets_light/sportsmot_train.
  Up to 3 dev attempts; one configuration is pinned for the gates.
- Gate: SportsMOT val (45 sequences), third use (first: G-0018, G-0019;
  second: G-0029..G-0031), by the owner's choice. Both arms are run on val
  at the same commit, each twice (A == B); the D10 val run of Goal 07
  (results/d10_val_gate.csv, commit 33f1d1a) is not reused as the baseline.
- The existing val CSVs of D10 (results/d10_val_gate.csv) and of the
  masked LK (results/d14_val_lkb.csv) are not compared with each other
  before the gates: that would be a look at gate data.

## Prior evidence
- D10 (Goal 07, direction 1): the D10 carrier at stride 12 against LK at
  stride 8 on SportsMOT val,
  G-0018 passed (HOTA CI lower bound −0.15093653766785042 > −1) and G-0019
  passed (IDSW −3.7425925925925925 ≤ 0); the outcome note
  (research/designs/2026-11-10-gated-light-carrier.outcome.md, claim audit
  clear) reports lower MOTA and DetA than LK stride 8 on the same runs.
- D14 (Goal 09, direction 1): the masked LK against plain LK at stride 12
  on SportsMOT val passed G-0029 (HOTA CI lower bound 0.3547681334601786),
  G-0030 (MOTA 1.373733188504682) and G-0031 (IDSW −7.35925925925926); the
  outcome note (research/designs/2026-11-17-masked-lk-vs-lk12.outcome.md,
  claim audit clear) reports DetA unchanged within its CI and the HOTA
  gain coming from association.
- Neither result tests the two together. The light carrier matches light
  boxes to the boxes after the LK step (sdb/track.py, run_sequence), so a
  different LK step can change both which tracks are re-anchored and where
  the remaining tracks go; how much margin this leaves is untested.

## Risks
- Val is used a third time, and this Goal was chosen after both
  components' val results were seen.
- The D10 carrier may already fix most of what the mask fixes, leaving no
  margin.
- Host instability: the D14 val run stopped five times (process-log
  2026-11-18); a host diagnosis that is not a research result, an
  untracked stress test with XMP off, had no failure in 60 min
  (process-log 2026-11-24). Runs keep A == B and resume.

## Stop rules
- Max directions K: 1
- Concept review every M consecutive negative directions: 3
- Resource budget: up to 3 dev attempts; no GPU training (both detector
  caches exist); calendar time to 2026-11-30

At each concept review the human chooses: continue (the next direction
names which negatives it is designed around), revise the concept (close
this Goal, open a new one), or refuted (close this Goal as negative
within the tested scope).

## Directions
<Appended as they open. Each line: date · Design Note path · outcome.>
- 2026-11-24 · research/designs/2026-11-24-masked-lk-light.md · closed negative 2026-11-25 (D15; G-0032 failed, G-0033 and G-0034 passed; configuration the first of up to 3 dev attempts, 1 run)
