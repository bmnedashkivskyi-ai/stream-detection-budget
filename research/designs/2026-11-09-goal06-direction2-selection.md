# Goal 06, direction 2: selection analysis

Date: 2026-11-09 · Owner request: "проведи додатковий відбірковий аналіз і вибери
перспективне рішення, інші познач як резервні".
Goal: research/goal-06-stronger-carrier.md. Direction 1 (D8, RAFT-small dense
flow) closed negative on the dev proxy (research/designs/2026-11-07-raft-carrier.outcome.md).

All numbers below are exploratory dev numbers on the 20 DanceTrack train1
sequences (not gate data; val was not touched). The oracle carriers read dev GT.
They are bounds for the selection, not results of any candidate.

## 1. How much can a carrier add at stride 12? (oracle bound)

`scripts/goal06_ceiling.sh` (code @ 9ed9207, 2026-11-09; A == B, wall
9 min 56 s) runs the LK tracker of `sdb/track.py` unchanged at stride 12
(12 phases). Calls, matching, births and removal stay as they are. Between
calls, each box is moved by an oracle (`scripts/goal06_carrier_ceiling.py`)
that follows the GT box with the largest IoU (≥ 0.3) at the previous frame:
- "trans": the box moves by the GT centre motion, and its size is kept;
- "full": the box is also mapped by the GT box's width and height change.

The same script runs LK with the detector called on every frame
(`results/goal06_every_dev.csv`). Means over the 20 sequences of per-sequence
HOTA. The difference and CI are against LK stride 8, using the gate's
statistic (paired bootstrap, seed 20261107):

| Carrier at stride 12 | HOTA | DetA (exploratory) | AssA (exploratory) | IDSW (exploratory) | Diff. vs LK s8 | CI lower |
|---|---|---|---|---|---|---|
| LK | an exploratory 26.15 | 49.09 | 14.99 | 158.9 | an exploratory −1.35 | an exploratory −1.86 |
| RAFT-small, D8 attempt 02 | an exploratory 25.66 | 48.82 | 14.51 | 163.5 | an exploratory −1.84 | an exploratory −2.62 |
| oracle trans | an exploratory 31.16 | 51.41 | 20.12 | 114.8 | an exploratory +3.66 | an exploratory +2.56 |
| oracle full | an exploratory 40.15 | 58.97 | 29.00 | 77.7 | an exploratory +12.65 | an exploratory +10.43 |
| LK, detector every frame (not stride 12) | an exploratory 32.05 | 59.79 | 18.55 | 287.5 | an exploratory +4.55 | an exploratory +2.95 |

Files: results/goal06_ceiling_dev.csv (sha256 6eb6242a…009a0) and
results/goal06_every_dev.csv (sha256 6a276a29…d4e). The table is printed by
`scripts/goal06_ceiling_summary.py` (output research/diagnostics/goal06_ceiling_summary_dev.txt).

Reading:
- The bar is not out of reach for a carrier. A carrier that moved each box
  with its person's centre (size kept) would clear the dev proxy with room
  to spare. LK covers about half of that motion (D8 diagnosis: median
  projection gain an exploratory 0.54).
- Following the person's box size and shape is worth about as much again,
  and more: "full" is an exploratory 9 HOTA above "trans". A carrier that
  moves points (LK, RAFT) cannot follow a box whose extent changes with the
  limbs, so D8's ceiling was low by construction.
- The oracle follows GT identity through its IoU choice. It is an upper
  bound and is not reachable. Calling the expensive detector on every frame
  raises DetA to the oracle level but more than doubles IDSW, because births
  and IoU matching happen on every frame.

## 2. Candidates

Costs are from torchvision weight metadata (COCO val2017 box mAP; GFLOPs per
image at the model's default size): Faster R-CNN R50-FPN v2 (our detector)
46.7 mAP, 280 GFLOPs. Faster R-CNN MobileNetV3-Large-FPN 32.8 mAP, 4.5 GFLOPs.
Faster R-CNN MobileNetV3-Large-320-FPN 22.8 mAP, 0.72 GFLOPs. SSDlite320
MobileNetV3 21.3 mAP, 0.58 GFLOPs. Keypoint R-CNN R50 137 GFLOPs. OpenCV 4.10
in .venv provides TrackerVit, TrackerNano and TrackerDaSiamRPN (their ONNX
models are not downloaded).

| # | Candidate | Follows size/shape | Main risk | Compute per frame |
|---|---|---|---|---|
| A | **Light detector re-anchoring**: MobileNetV3-Large-FPN Faster R-CNN on every frame; its person boxes are matched to tracks by IoU; a matched track takes the light box; unmatched tracks move by LK; only the expensive detector at stride 12 creates tracks | yes (from detections) | weaker detector: misses and loose boxes; snapping to the wrong person in crowds | ≈ 4.5 GFLOPs + LK; at stride 12 the expensive detector adds 280/12 ≈ 23 GFLOPs per frame |
| B | Learned single-object tracker per track (OpenCV VitTrack or NanoTrack), template reset at each detector call | partly (box regression) | DanceTrack dancers look alike: Siamese trackers drift to distractors; cost grows with the number of tracks; ONNX models from opencv_zoo | small per track, × tracks |
| C | LK with a motion correction: extrapolate a track's velocity from its last two detector boxes and blend it with LK to fix under-following | no (translation only) | DanceTrack motion is erratic (D2's Kalman carrier was weak); ceiling is "oracle trans" | ≈ LK |
| D | Pose (Keypoint R-CNN) as carrier | yes | half the expensive detector's cost | 137 GFLOPs |
| E | Dense point tracking (e.g. CoTracker) | partly | non-commercial weights licence, GPU-heavy, same point-motion limit as D8 | high |

## 3. Choice — my call (OC-083), owner may veto

**Selected: A, light-detector re-anchoring.** It is the only cheap candidate
that can follow box size and shape. The oracle says that is where most of the
headroom is. Its compute stays well below the expensive detector's: 4.5
against 280 GFLOPs, which is reported next to the gate as Goal 06 requires.
Its inputs can be cached and checked twice like the existing detections.

**Reserves (Parked-finding entries in the Ledger):**
1. B, learned single-object tracker per track. Next if A fails because the
   light detector misses dancers and not because of wrong snaps.
2. C, LK with motion correction. The cheapest option. Its ceiling (oracle
   trans) clears the dev proxy, but D2 and D8 suggest a point-motion carrier
   gains little here.

Dropped: D (cost about half the expensive detector's, against the Goal's
purpose); E (licence, cost and the D8 limit).

Scope note for the owner: candidate A puts a second, cheap detector between
the expensive detector's calls. Goal 06 says "a box carrier stronger than the
LK tracker". I read a cheap detector used only to move existing tracks as a
carrier: it creates no tracks, and its compute is reported. If the owner reads
the Goal as "trackers without any detector", B becomes the choice.
