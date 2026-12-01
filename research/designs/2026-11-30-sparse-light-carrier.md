# Design Note: D10 carrier with the light detector on a fixed sparse set of frames, at stride 12, against LK at stride 8, gated on MOT17 train

Date: 2026-11-30 · Status: approved by the owner after one builder-check round (calls OC-141..OC-146)
Goal: research/goal-12-cheap-light-carrier.md (direction 1 of K = 1, "D18")

## Hypothesis
On MOT17 train (7 videos, second use), with the torchvision Faster R-CNN
R50-FPN v2 detector (COCO person) at a fixed stride of 12 (all 12 phases)
and the MobileNetV3-Large-FPN light detector (COCO person), the carrier
"lights" (the D10 carrier, configs/d10_attempt01.json, whose light-box
snap runs only on the non-call frames at a fixed set of offsets after each
call; LK alone on the others), configuration pinned on SportsMOT train,
against the LK tracker at stride 8 (all 8 phases), per-sequence phase
means:
1. has a mean HOTA difference above −1;
2. has no more identity switches on average;
3. spends less detector time per frame on average.

## Grounding: what was actually read or run
- sdb/track.py carrier "light": on every non-call frame t ≥ 2 the LK step
  runs, then `snap_boxes` with the light boxes of frame t (score ≥
  light_score), with D10's ambiguity veto. `since` counts frames since the
  last call (0 on a call frame, 1..11 between calls at stride 12).
- research/diagnostics/g12_dev_lk_vs_d10.py (dev, exploratory, output
  research/diagnostics/g12_dev_lk_vs_d10_output.txt), against LK stride 8
  on the 45 SportsMOT train sequences:
  - LK stride 12 (no light frames): HOTA an exploratory −1.417 (CI
    [−1.592, −1.241]), IDSW an exploratory +2.595 (CI [+0.923, +4.499]);
  - D10 stride 12 (light on all 11 non-call frames per interval): HOTA an
    exploratory −0.360 (CI [−0.728, +0.007]), IDSW an exploratory −4.116
    (CI [−6.281, −2.024]).
  So the light snap is what moves both metrics across the bars on dev;
  how much of it survives on fewer frames was not measured.
- research/diagnostics/g12_cache_timing.py (dev, exploratory): expensive
  detector an exploratory 61.77 ms per frame (median an exploratory
  42.32), light an exploratory 12.05 ms; the D10 outcome note gives an
  exploratory 43.13 ms and an exploratory 12.39 ms on val.
- Time arithmetic (exact, from the gate's formula): with the expensive
  detector at stride 12 and n light frames per 12-frame interval, the
  candidate is cheaper than LK stride 8 iff n × L / 12 < H / 8 − H / 12,
  i.e. L / H < 1 / (2n), where L and H are the light and expensive
  per-frame means. n = 1 needs L / H < 0.5; n = 2 needs L / H < 0.25.
  L / H is an exploratory 0.195 from the train means and an exploratory
  0.287 from the val means, so n = 2 passes or fails on which caches are
  used; n = 1 passes on both.

## The carrier — my calls (decisions-log OC-141..OC-143)
- OC-141: new carrier value `"lights"` in `run_sequence`, exactly "light"
  except that the light snap (and D10's veto) runs only on non-call frames
  whose `since` is in `light_at`; on the other non-call frames only the LK
  step runs. Calls, matching, births and removal unchanged.
- Config keys: those of configs/d10_attempt01.json with carrier "lights",
  plus `light_at`: a non-empty sorted list of distinct ints in 1..11.
  `parse_lights_config(path) -> (dict, sha256)`.
- OC-142: light frames of a run = the non-call frames t ≥ 2 with `since`
  in `light_at` (the frames the light detector would run on), counted per
  job as `light_frames` in the timing file. LK stride 8 has 0; "light"
  counts every non-call frame t ≥ 2.
- Golden tests: "light" and every other carrier unchanged; "lights" with
  `light_at` = 1..11 equals "light" byte for byte (a dict passed
  directly; test on a synthetic and one real train sequence).

## Detector time (OC-143)
Per (sequence, phase): (calls × H_seq + light_frames × L_seq) / frames,
where H_seq and L_seq are the means of `ms_per_frame` of that sequence's
expensive and light cache files, frame 1 excluded; per sequence the mean
over the phases; the value is the mean over sequences. `calls` and
`frames` come from the results CSV, `light_frames` from the timing file.
Only the caches named in data_manifest/README.md are read (sha256
checked).

## Data
- Dev: the 45 SportsMOT train sequences, all phases, A and B. Dev base:
  LK stride 8 in results/d10_dev_base.csv (schedule stride8, 8 phases),
  and its caches for the time condition.
- Gate: MOT17 train, 7 videos, caches as prepared for D16
  (data_manifest/README.md); second use. Nothing of D18 runs on it, and
  its cached timings are not read, before the pin Ruling.

## Iteration budget and pin rule (owner: K = 1, up to 3 attempts, Ruling 2026-11-30)
- OC-144 pin rule, on dev against LK stride 8: HOTA paired bootstrap 95%
  CI lower bound > −1 (seed 20261125), mean IDSW difference ≤ 0, mean
  detector time (OC-143, SportsMOT train caches) below LK stride 8's.
  First attempt meeting all three is pinned (pin Ruling by the
  Orchestrator).
- OC-145 attempts: attempt 01 `light_at` = [6] (n = 1, one light frame in
  the middle of each interval). Attempts 02 and 03, only if the one
  before fails: one change against the attempt just before, chosen by the
  Orchestrator and logged (iteration log and an OC) before the run,
  keeping n = 1 (the offset, or one of snap_iou, amb_iou, light_score).
  Three attempts without a pass: `Direction-closed` negative, Goal 12
  concept review.
- Calendar: about 3.5 h per attempt (A and B), the MOT17 run after the
  pin; fits by 2026-12-05. OC-146: past 2026-12-05 with runs unfinished,
  nothing more runs until the owner's Ruling.

## Proposed gates (MOT17 train; per sequence, 12-phase mean of the candidate − 8-phase mean of LK stride 8)
- G-0041 (HOTA): mean difference > −1.
- G-0042 (identity): mean IDSW difference ≤ 0.
- G-0043 (time): mean detector time per frame (OC-143, MOT17 caches) of
  the candidate − that of LK stride 8 < 0.
- Files results/d18_mot17_lights.csv (candidate, stride12) and
  results/d18_mot17_lk8.csv (LK, stride8), with timing files. Sentinels
  −1e9 / +1e9 / +1e9 unless both files have the 7 sequences with exactly
  the expected phases. CIs (seed 20261125), MOTA and DetA reported, not
  gated. Bars from the owner's Goal 12 Ruling.

## Scope of claim
A pass of all three licenses: "on MOT17 train (7 videos, second use),
with these two detectors, the expensive one at stride 12, the D10 carrier
with the light detector on <n> fixed frame(s) per interval (configuration
pinned on SportsMOT train as attempt <k> of up to 3) keeps a mean HOTA
difference above −1 and no more identity switches on average against LK
at stride 8, with less detector time per frame by the cached timings of
one machine (RTX 4070 Ti, batch 1); CIs reported". It does not license
claims about the LK step's or the snap's CPU time, end-to-end speed,
other hardware or batching, other strides, detectors or datasets, or a
significant difference.

## Non-goals
- Choosing light frames adaptively (from tracker state); running the light
  detector on call frames; any change to calls, matching, births or
  removal.

## Named risk
One light frame per interval may not carry enough of D10's gain: dev HOTA
lies between LK stride 12 (an exploratory −1.417) and D10 (an exploratory
−0.360), and the pin fails on the HOTA CI bound or on IDSW. The attempts'
diagnostics against both would show where it lands.

## Other risks
- Gate power: 7 videos; the gates are means.
- Selection: dev SportsMOT train has seen many configurations in earlier
  Goals; the pin uses the same sequences.
- MOT17 cached timings were made under unknown host load; the time gate
  uses them as recorded. n = 1 keeps the bar met unless L / H ≥ 0.5 there.
- Domain shift from SportsMOT to MOT17.
