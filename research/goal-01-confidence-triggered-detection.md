# Goal Note: Confidence-triggered detection vs fixed stride on DanceTrack

Date: 2026-11-05 · Status: revised (closed 2026-11-05; see Ledger Goal-closed)

Commit this note and record a `Goal-opened` Ledger entry before the
first direction under it (spec §4.6, ADR-0006). The numbers below are
fixed at commit time; changing them is a human Ruling in the Ledger.

## Question
On DanceTrack, when a cheap optical-flow tracker carries boxes between
detector calls, does triggering the detector on the tracker's own
confidence keep HOTA close to running the detector on every frame while
cutting detector calls, compared with a fixed detection stride of the
same average number of detector calls?

## What counts as an answer
- Positive: a direction passes its pre-committed gates on DanceTrack val
  (unspent until then): the confidence-triggered rule beats the
  equal-cost fixed stride on HOTA, and stays within the gate's margin
  of every-frame detection, at the gate's call fraction.
- Negative: K directions close without passing, or a concept review
  rules the concept refuted. The scope is this detector (torchvision
  Faster R-CNN R50-FPN v2, COCO person), this tracker (Lucas–Kanade box
  propagation with SORT-style association) and DanceTrack val. It says
  nothing about other detectors, trackers or benchmarks.

## Prior evidence
Read for this note (background drafts, not peer-reviewed; read-only):
- `~/research/stagging/perekhresnyi-ohliad-novyzna-napriamky.md` §4 H2:
  no source in that series couples compute adaptation to the tracker's
  confidence during continuous tracking; H3: no source in that series
  reports behaviour separately under target loss or occlusion.
- `~/research/stagging/stattia-4-bahatoobiektne-suprovodzhennia-mot-edge.md`
  §4.3: HopTrack (Li et al., 2024), as summarised there, uses
  content-aware dynamic sampling of detection frames for MOT on edge
  hardware. It is the closest prior mechanism. Not read first-hand here,
  so the Grounding of any direction that leans on it must read it.
  §5.5: in MOT, targets entering and leaving the frame are routine, not
  edge cases.
Not yet read: adaptive key-frame / detect-or-track literature. A
direction's Design Note cites what it reads.

## Stop rules
- Max directions K: 3
- Concept review every M consecutive negative directions: 3
- Resource budget: 10 GPU-hours and calendar time to 2026-11-12. Extending
  either is a human Ruling.

At each concept review the human chooses: continue (the next direction
names which negatives it is designed around), revise the concept (close
this Goal, open a new one), or refuted (close this Goal as negative
within the tested scope).

## Directions
- 2026-11-05 · research/designs/2026-11-05-budgeted-confidence-trigger.md · closed negative on the dev proxy (attempt 3 of 10; gates unevaluated)
