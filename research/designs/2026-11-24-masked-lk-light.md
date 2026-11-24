# Design Note: D10 light carrier with the background-masked LK step at fixed stride 12 on SportsMOT

Date: 2026-11-24 · Status: approved by the owner after one builder-check round (calls OC-115..OC-119)
Goal: research/goal-10-masked-lk-light.md (direction 1 of K = 1, "D15")

## Hypothesis
On SportsMOT val (45 sequences), with the torchvision Faster R-CNN R50-FPN
v2 detector (COCO person) at a fixed stride of 12 (all 12 phases, the same
calls for both arms) and the MobileNetV3-Large-FPN light detector, the D10
carrier (configs/d10_attempt01.json) whose LK step between calls is D13's
background-masked step (carrier "lkb" rule), against the D10 carrier with
the plain LK step, per-sequence 12-phase means:
1. has a HOTA difference whose 95% paired bootstrap CI lower bound is
   above 0;
2. has a higher MOTA on average;
3. has no more identity switches on average.

## Grounding: what was actually read or run
- `sdb/track.py` `run_sequence`: carrier "light" takes the plain LK step
  (`flow_box`) for every track on every frame t ≥ 2, then on non-call
  frames matches the light boxes of frame t to the boxes after the LK step
  (`snap_boxes`, Hungarian IoU ≥ snap_iou, light score ≥ light_score,
  ambiguity veto amb_iou) and replaces matched boxes (`snap = "replace"`).
  Carrier "lkb" replaces only the LK step: `background_motion` once per
  frame from all track boxes, then `masked_flow_box` per track with bg_tol
  and fg_min. The two changes touch different stages of the same loop.
- results/d10_dev_attempt01.csv (D10 attempt 01 on the 45 SportsMOT train
  sequences, stride 12, commit 0a57811) and its timing file: per job,
  snap_pairs and snap_vetoed counts, so the light carrier re-anchors part
  of the tracks on non-call frames, not all.
- results/d13_dev_attempt01.csv (masked LK attempt 01 on the same
  sequences, commit ac681d1).
- Both detector caches exist for SportsMOT train and val
  (runs/dets/sportsmot_*, runs/dets_light/sportsmot_*), each computed twice
  and matched (data_manifest).
- Not measured, and not to be measured before the gates: the combined
  carrier on any data (attempt 01 is that run); any comparison between
  results/d10_val_gate.csv and results/d14_val_lkb.csv (gate data).

## The carrier — my calls (decisions-log OC-115..OC-117)
- New carrier value `"lightb"` in `run_sequence`. Config keys: the D10 keys
  of configs/d10_attempt01.json (light_model, light_score, snap_iou, snap,
  amb_iou) plus `bg_tol` and `fg_min` (as "lkb"); `carrier` = "lightb".
- Step on frame t ≥ 2: exactly "lkb"'s step (background motion from all
  track boxes before this frame's step, then `masked_flow_box` per track);
  then, on non-call frames, exactly "light"'s snap with its config. Calls,
  matching, births and removal unchanged.
- Golden tests: carrier "light" with configs/d10_attempt01.json and carrier
  "lkb" with configs/d13_attempt01.json give byte-identical output to the
  code at HEAD before the change; "lightb" with fg_min > 1 (mask never
  taken) equals "light" byte for byte.
- Timing counters of both parents (lk_steps, masked_steps, dropped_steps,
  bg_frames, snap_pairs, snap_vetoed) in the timing file.

## Data
- Dev: the 45 SportsMOT train sequences, all 12 phases of stride 12, each
  run A and B (A == B).
- Dev base: D10 attempt 01 re-run at the D15 code commit (the light arm's
  path is unchanged, so it should equal results/d10_dev_attempt01.csv;
  a difference is reported and the re-run is the base).
- Gate: SportsMOT val, 45 sequences, third use (owner's Goal 10 Ruling);
  both arms run on val at the pinned commit, A and B.
- The new D10 val run is checked against results/d10_val_gate.csv by an
  equality test of the metric columns only (the script prints "equal" or
  the number of differing rows, no metric values); a difference is
  reported in the outcome note and the new run stays the baseline
  (OC-117).

## Iteration budget and pin rule (owner: up to 3 attempts; rule my call, OC-118)
- Attempt 01: D10 keys of configs/d10_attempt01.json with bg_tol 1.0,
  fg_min 0.25 (D14's configuration, which passed on val against plain LK;
  not fit to the combination).
- Attempts 02 and 03, only if the previous one fails the pin rule: change
  one of bg_tol or fg_min, written into the iteration log with the reason
  before the run. The D10 keys never change; a change of rule is a new
  direction.
- Pin rule, on dev against the dev base, per-sequence 12-phase means: the
  same three conditions as the gates (HOTA paired bootstrap 95% CI lower
  bound > 0 with seed 20261124; mean MOTA difference > 0; mean IDSW
  difference ≤ 0). The first attempt that meets all three is pinned (a pin
  Ruling quoting the config sha256 and the commit); no attempt after it is
  run. Three attempts without a pass: `Direction-closed` negative, no val
  run, then the Goal 10 concept review.
- Calendar: an A+B dev pass took about 3.5 h for the LK carriers (D12,
  D13); with the light carrier, the base and up to 3 attempts plus the 4
  val passes fit by 2026-11-30 only if run back to back, one at a time
  (≤ 4 workers). If 2026-11-30 arrives with runs unfinished, nothing more
  is run until the owner records a Ruling (extend, or close the direction
  negative with the attempts run so far) (OC-118).

## Proposed gates (SportsMOT val; per sequence, 12-phase mean of results/d15_val_lightb.csv − 12-phase mean of results/d15_val_d10.csv, both stride12)
- G-0032 (HOTA): lower bound of the 95% paired bootstrap CI, seed
  20261124, 10,000 resamples, numpy percentile 2.5, > 0. The 45 sequences
  are the resampling unit.
- G-0033 (MOTA): mean difference > 0.
- G-0034 (identity): mean IDSW difference ≤ 0.
- Sentinels: −1e9 (G-0032, G-0033) or +1e9 (G-0034) unless both files have
  exactly 12 stride12 rows (phases 0..11) for the same 45 sequences.
  Bars from the owner's Goal 10 Ruling; DetA reported, not gated.

## Scope of claim
A pass of all three licenses: "on SportsMOT val (third use), with this
detector at a fixed stride of 12 and the D10 light-detector carrier, the LK
step that drops grid points moving like the background outside the track
boxes (configuration pinned on SportsMOT train as the first of up to 3
attempts to meet the dev pin rule; the number run is stated)
gives higher HOTA (95% CI lower bound above 0), higher mean MOTA and no more
identity switches on average than the same carrier with the plain LK step;
DetA reported, not gated". It does not license claims about call savings,
other strides, detectors or datasets, which of the two stages causes the
gain, or net compute.

## Non-goals
- Changing the D10 snap rules, the detectors, the schedule, call-time
  association, births or removal; a comparison with LK stride 8.

## Named risk
The light carrier already re-anchors many tracks on non-call frames, so the
masked step may change little: the dev differences would be small with a
CI lower bound at or below 0, and the direction closes negative after the
attempts. We would see dev HOTA differences near 0 next to the counters
(masked_steps share, snap_pairs against the dev base); no per-frame count
of snap matches changed by the mask is built (OC-119).

## Other risks
- The masked step changes which tracks match a light box (the snap uses the
  boxes after the step), which can move identities either way.
- Selection: the Goal was chosen after both components' val results were
  seen; val is used a third time.
- Host instability: duplicate runs, A == B, resume; XMP now off.
