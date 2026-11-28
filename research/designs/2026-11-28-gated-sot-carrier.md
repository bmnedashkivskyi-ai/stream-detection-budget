# Design Note: single-object tracker per track with an ambiguity fallback to LK, at fixed stride 12, gated on MOT17 train

Date: 2026-11-28 · Status: approved by the owner after one builder-check round (calls OC-135..OC-140)
Goal: research/goal-11-sot-carrier.md (direction 2 of K = 2, "D17")

## Designed around D16's negative
D16 (research/designs/2026-11-25-sot-carrier.outcome.md, claim audit clear) closed negative on the dev
pin rule: all 3 attempts failed the IDSW condition. Its best attempt (03, NanoTrack, no threshold) held
the HOTA and MOTA conditions with an exploratory IDSW difference of +4.03. Freezing low-score updates
(attempt 02) made identity switches worse where it fired often. D17 keeps attempt 03's tracker and
changes only what happens when a track's new box overlaps another track's box.

## Hypothesis
On MOT17 train (7 videos), with the torchvision Faster R-CNN R50-FPN v2 detector (COCO person) at a
fixed stride of 12 (all 12 phases, the same calls for both arms), the carrier "sotg" (one OpenCV
NanoTrack per track; when a track's updated box overlaps another track's updated box, that track takes
the plain LK step instead and its tracker is re-initialised on the LK box), configuration pinned on
SportsMOT train, against the D10 carrier (configs/d10_attempt01.json), per-sequence 12-phase means:
1. has a higher mean HOTA; 2. has a higher mean MOTA; 3. has no more identity switches on average.

## Grounding: what was actually read or run
- D16 code (`sdb/track.py` carrier "sot", commits f62f6db, 1845759): per-track trackers, re-init on
  the OC-129 path, minimum box 2 px (OC-132). Carrier "light" (D10): `flow_box` LK step on grey frames
  at FLOW_SCALE and D10's ambiguity veto (amb_iou 0.3) on light-box snaps.
- research/diagnostics/d17_overlap_diag.py on the A-pass tracker files of stride 12 phase 0, 45 train
  sequences (output research/diagnostics/d17_overlap_diag_output.txt; exploratory):
  - D16 attempt 03: an exploratory 5,229 identity switches, of which an exploratory 2,416 (0.462)
    happened where the newly matched track's box overlapped another reported track's box at
    IoU ≥ 0.3; such overlaps hold an exploratory 0.107 of all matched (GT, track) pairs.
  - D10 base: an exploratory 3,825 switches, an exploratory 981 (0.256) overlapped; overlaps hold an
    exploratory 0.065 of matched pairs.
  - The excess of switches over D10 (an exploratory +1,404) is matched by the excess of overlapped
    switches (an exploratory +1,435).
- D16 attempt 03 cost: mean per-frame carrier time an exploratory 352.60 ms, 21 h 06 min for A + B.

## The carrier — my calls (decisions-log OC-135..OC-137)
- New carrier value `"sotg"` in `run_sequence`, without a light detector. Everything as "sot"
  (OC-120, OC-129, OC-131, OC-132) except: on every frame t ≥ 2, after all trackers have updated,
  every track whose box (after its own update or fallback rule) has IoU ≥ amb_iou with any other
  track's updated box is ambiguous; an ambiguous track's box becomes the plain LK step (`flow_box`)
  from its box before this frame's update, and its tracker is re-initialised on that LK box. The
  check uses all tracks, misses included; both tracks of an overlapping pair are ambiguous. Calls,
  matching, births and removal unchanged. Track conf: the tracking score if not ambiguous, else the
  LK conf.
- Config keys exactly: `carrier` ("sotg"), `model` ("vit" | "nano"), `min_score` (as "sot"),
  `amb_iou` (float, 0 < x < 1). `parse_sotg_config(path) -> (dict, sha256)`.
- Timing counters: those of "sot" plus `sotg_ambiguous` (ambiguous track updates).
- Golden tests: "sot" (and every other carrier) byte-identical to HEAD before the change; "sotg" with
  amb_iou above 1 (a dict passed directly; the parser rejects it) equals "sot" byte for byte.
- Frames: BGR for the trackers and grey at FLOW_SCALE for LK, each loaded once per frame.
- One ambiguity pass per frame over the updated boxes (after the OC-129 path); a track that failed
  its update and is ambiguous is re-initialised on its LK box (the counters count both; only the
  last init stays).

## Data
- Dev: the 45 SportsMOT train sequences, all 12 phases of stride 12, A and B. Dev base:
  results/d15_dev_d10.csv (as D16, OC-123).
- Gate: MOT17 train, 7 videos, first use, as prepared for D16 (data_manifest/README.md); nothing of
  D17 runs on it before the pin Ruling.

## Iteration budget and pin rule (owner: up to 3 attempts for D17, Ruling 2026-11-28; rule as D16, OC-138)
- Attempt 01: model "nano", min_score 0.0, amb_iou 0.3 (D10's veto value; D16 attempt 03's tracker).
- Attempts 02 and 03, only if the previous one fails: change one of amb_iou or model against the
  attempt just before, chosen by the Orchestrator and logged with the reason (iteration log and an
  OC) before the run; the next attempt starts without waiting (OC-140). The Goal note's budget of
  "up to 3 dev attempts" was spent by D16; the owner gave D17 up to 3 more (Ruling 2026-11-28).
- Pin rule as D16 (OC-124): on dev against the dev base, HOTA paired bootstrap 95% CI lower bound > 0
  (seed 20261125), mean MOTA difference > 0, mean IDSW difference ≤ 0; first attempt to meet all
  three is pinned (the Orchestrator records the pin Ruling, as OC-130). Three attempts without a
  pass: `Direction-closed` negative, then the Goal 11 concept review (K = 2 reached).
- Calendar: about 21 h per attempt (A + B), one run at a time; 3 attempts and the MOT17 run fit by
  2026-12-05 only back to back. If 2026-12-05 arrives with runs unfinished, nothing more runs until
  the owner's Ruling (OC-139).

## Proposed gates (MOT17 train; per sequence, 12-phase mean of results/d17_mot17_sotg.csv − 12-phase mean of results/d17_mot17_d10.csv, both stride12)
- G-0038 (HOTA): mean difference > 0. G-0039 (MOTA): mean difference > 0. G-0040 (identity): mean
  IDSW difference ≤ 0. Sentinels −1e9 / −1e9 / +1e9 unless both files have exactly 12 stride12 rows
  for the same 7 sequences. CIs (seed 20261125), DetA, AssA reported, not gated. Bars from the
  owner's Goal 11 Ruling. G-0035..G-0037 (D16) stay without a result.

## Scope of claim
A pass of all three licenses: "on MOT17 train (7 videos, first use), with this detector at a fixed
stride of 12, carrying boxes with one OpenCV <model> tracker per track that falls back to the LK step
when tracks overlap (configuration pinned on SportsMOT train as the first of up to 3 attempts of the
second direction of this Goal; the number run is stated) gives a higher mean HOTA, a higher mean MOTA
and no more identity switches on average than the D10 light-detector carrier; CIs and DetA reported".
It does not license claims about which part causes a gain, call savings, other strides, detectors or
datasets, a significant difference, or compute (about 5× the D10 carrier's per-frame time on dev).

## Non-goals
- The light-detector snap; changing calls, matching, births or removal; a learned association.

## Named risk
Overlaps are common in team sports (an exploratory 0.107 of matched pairs under D16 attempt 03), and
LK on those frames may lose the box quality the tracker gave: HOTA and MOTA gains over D10 would shrink
while IDSW falls, and the pin fails on HOTA or MOTA instead. The sotg_ambiguous share and DetA against
D16 attempt 03 would show it.

## Other risks
- Selection: the dev data has now seen 3 D16 configurations; D17 adds up to 3 more on the same
  sequences.
- The overlap diagnostic is a correlation on phase 0; it does not show that the fallback removes the
  switches.
- Re-initialising on the LK box in a crowd may take a template with the neighbour in it.
- Calendar: three 21 h attempts leave little slack before 2026-12-05.
