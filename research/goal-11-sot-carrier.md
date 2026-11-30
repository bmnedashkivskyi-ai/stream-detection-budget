# Goal Note: A learned single-object tracker per track vs the D10 light carrier at fixed stride 12 (gates on MOT17 train)

Date: 2026-11-25 · Status: closed within the tested scope, 2026-11-30 (Ledger Goal-closed; D16 negative on the dev pin rule; D17 (configs/d17_attempt01.json, first D17 attempt, 4th Goal 11 configuration on dev) passed G-0038, G-0039 and G-0040 on MOT17 train, first use, with every margin inside a bootstrap 95% CI that includes 0, so no difference from the D10 carrier is shown; outcome note research/designs/2026-11-28-gated-sot-carrier.outcome.md)

Commit this note and record a `Goal-opened` Ledger entry before the
first direction under it (spec §4.6, ADR-0006). The numbers below are
fixed at commit time; changing them is a human Ruling in the Ledger.

## Question
With the expensive detector at the same fixed stride of 12 (the same
calls), does a carrier built on a learned single-object tracker run per
track (OpenCV TrackerVit or TrackerNano, template reset at each detector
call) carry boxes better between calls than the D10 carrier
(configs/d10_attempt01.json: ambiguity-gated re-anchoring of LK tracks to
a light detector)? The setup is the torchvision Faster R-CNN R50-FPN v2
detector (COCO person) and, for the D10 arm, the MobileNetV3-Large-FPN
light detector (COCO person); all 12 phases of stride 12 for both arms.
It is a carrier comparison at equal calls, not a call-savings question.

## What counts as an answer
- Positive: the direction passes all three pre-committed gates on MOT17
  train (gate data), per-sequence difference (12-phase mean candidate −
  12-phase mean D10 carrier): mean HOTA difference > 0; mean MOTA
  difference > 0; mean IDSW difference ≤ 0. The 95% paired bootstrap CI of
  each difference and DetA are reported, not gated.
- Negative: a gate fails, or the direction closes without passing. Scope:
  these detectors, the configuration pinned on dev, MOT17 train (7
  videos), stride 12.

## Data
- Dev: SportsMOT train (45 sequences), with the R50 cache
  runs/dets/sportsmot_train and the light cache
  runs/dets_light/sportsmot_train. Up to 3 dev attempts; one configuration
  is pinned for the gates.
- Gate: MOT17 train, the 7 videos with public ground truth (MOT17 lists
  each video three times, once per public detector; the images and ground
  truth are shared, so the unit is the video). First use: no run of this
  project has touched MOT17. It is not on disk yet: download, both detector
  caches (each computed twice and matched) and the evaluation setup come
  before any gate run, and nothing of a direction is run on it before its
  pin Ruling.
- MOT17 is a different domain from the dev data (street pedestrians,
  moving and static cameras, different frame rates), so a pass is a
  transfer result.

## Prior evidence
- The single-object tracker carrier was parked on 2026-11-09 as reserve 1
  of Goal 06 (Ledger Parked-finding "Goal 06 reserve: learned
  single-object tracker per track as the carrier";
  research/designs/2026-11-09-goal06-direction2-selection.md, option B:
  "partly (box regression)"; risks: look-alike people as distractors, cost
  growing with the number of tracks). It has not been run.
- D10 (Goal 07, direction 1): the D10 carrier at stride 12 against LK at
  stride 8 on SportsMOT val passed G-0018 (HOTA CI lower bound
  −0.15093653766785042 > −1) and G-0019 (IDSW −3.7425925925925925 ≤ 0);
  the outcome note (research/designs/2026-11-10-gated-light-carrier.outcome.md,
  claim audit clear) reports lower MOTA and DetA than LK stride 8 on the
  same runs.
- D15 (Goal 10, direction 1): replacing D10's LK step by the
  background-masked LK step showed no detected HOTA difference on
  SportsMOT val (G-0032 failed, −0.15643362483118833); the outcome note
  (research/designs/2026-11-24-masked-lk-light.outcome.md, claim audit
  clear) reports light-box snaps changed by 0.09% while the mask was taken
  on 33.7% of LK steps.
- OpenCV 4.10.0 in .venv provides cv2.TrackerVit and cv2.TrackerNano
  (checked 2026-11-25); their ONNX models are not on disk.

## Risks
- Gate power: 7 videos. The gates are means, not CI bounds, so a pass can
  sit inside the noise; the CIs are reported next to them.
- Domain shift from SportsMOT (dev) to MOT17 (gate): a configuration
  pinned on dev may not transfer.
- Cost: one tracker update per track per frame; run time grows with the
  number of tracks (SportsMOT and MOT17 frames hold many people).
- Look-alike people (players in the same kit) can pull a tracker onto
  another person.

## Stop rules
- Max directions K: 1, raised to 2 by the owner (Ledger Ruling 2026-11-28 "Goal 11 concept review: continue, K raised to 2")
- Concept review every M consecutive negative directions: 3
- Resource budget: up to 3 dev attempts (D16), and up to 3 more for D17 (Ledger Ruling 2026-11-28 "D17 attempt budget: up to 3 dev attempts"); no GPU training (pretrained
  ONNX models); calendar time to 2026-12-05, MOT17 set-up included

At each concept review the human chooses: continue (the next direction
names which negatives it is designed around), revise the concept (close
this Goal, open a new one), or refuted (close this Goal as negative
within the tested scope).

## Directions
<Appended as they open. Each line: date · Design Note path · outcome.>
- 2026-11-25 · research/designs/2026-11-25-sot-carrier.md · closed negative 2026-11-28 on the dev pin rule (D16; 3 of 3 attempts, each failed the IDSW condition; MOT17 not used)
- 2026-11-28 · research/designs/2026-11-28-gated-sot-carrier.md · closed 2026-11-30, G-0038, G-0039 and G-0040 passed on MOT17 train with every margin inside a bootstrap 95% CI that includes 0 (D17; first of up to 3 D17 attempts, 4th Goal 11 configuration on dev; outcome note with the critic's conditions)
