# Outcome: D9 (Goal 06, direction 2), light-detector re-anchoring carrier at fixed stride 12

Date: 2026-11-10 · Status: G-0017 passed on DanceTrack val (value
−0.9691300907283805, bar > −1; blind recompute equal). The gate cleared its
bar by 0.03, which is inside the noise (results-critique, Ledger Ruling
2026-11-09 "results-critique: G-0017 — blocking (claims)"). This note uses
the critic's wording, as the owner decided (Ruling 2026-11-10 "Owner
accepts the critic's wording for G-0017").

## What was run
- Expensive detector: torchvision Faster R-CNN R50-FPN v2 (COCO person),
  called on a fixed stride of 12 and averaged over all 12 phases.
- Light detector: torchvision Faster R-CNN MobileNetV3-Large-FPN (COCO
  person), cached on every frame. On every frame between calls, each
  track's LK-moved box is matched by IoU (≥ 0.5) to light boxes with score
  ≥ 0.5, and a matched track takes the light box.
- The light detector only moves existing tracks. Births, removal and
  association at calls are those of the LK tracker in `sdb/track.py`.
- One configuration was tried (configs/d9_attempt01.json): best of 1. It
  met the dev proxy on its first attempt and was pinned. The budget was
  N = 10.
- Comparison: the LK tracker at a fixed stride of 8 (8-phase mean) from
  results/d7_val_gate.csv.
- Gate data: DanceTrack val, 25 sequences. This is the second evaluation on
  val, after G-0015 (Goal 05). The LK stride-8 and stride-12 results on val
  were known before D9 was designed (Ruling 2026-11-07 "Goal 06 reuses
  DanceTrack val"). The carrier was not tuned on val.
- Dev data: 20 DanceTrack train1 sequences, none shared with val.
- Every cache and run was computed twice and was byte-identical, or
  within compare_dets tolerances for the caches.

## Gate result
G-0017 is the lower bound of the 95% paired bootstrap CI (seed 20261107)
of the per-sequence HOTA difference, light carrier at stride 12 minus LK at
stride 8, on DanceTrack val: −0.9691300907283805, bar > −1, **passed**
(research/gates/G-0017.toml).

So non-inferiority within 1 HOTA point is shown, by 0.03 above the bar.
That margin does not survive two checks the critic ran
(research/diagnostics/G-0017_critique.py, output in
research/diagnostics/G-0017_critique_output.txt):
- a t-based lower bound gives −1.011, below the bar;
- dropping any one of 10 of the 25 sequences moves the bootstrap lower
  bound below −1 (lowest: −1.123 without dancetrack0097).

The point estimate against LK stride 8 is about equal: the mean
per-sequence HOTA difference is +0.075, with 95% CI [−0.969, +1.042]. On dev
the same difference was an exploratory +1.23 (single attempt). It shrank to
+0.08 on val.

## Other metrics on val (critic's script; per-sequence means, 25 sequences)
| | Light carrier, stride 12 | LK stride 8 | LK stride 12 |
|---|---|---|---|
| HOTA | 30.80 | 30.72 | 29.42 |
| DetA | 54.18 | 54.27 | 51.50 |
| AssA | 18.61 | 18.54 | 18.01 |
| MOTA | 54.22 | 56.65 | 51.35 |
| IDSW | 152.0 | 138.3 | 129.0 |

- Against LK stride 8, MOTA is worse by 2.43 (95% CI [−4.19, −0.80]) and
  IDSW is higher by 13.7 per sequence (CI [+5.0, +23.9]). The design named
  identity errors from snapping as the main risk.
- Against LK at the same stride of 12, HOTA is higher by 1.38 (CI
  [0.12, 2.50]). The DetA difference (+2.67, CI [1.28, 4.15]) is clearly
  positive; the AssA difference (+0.59) has a CI that includes 0.

## Compute
Mean ms per frame, frame 1 excluded, batch 1, RTX 4070 Ti, from the caches'
timing (scripts/d9_timing.py, research/diagnostics/d9_timing.txt):
- light detector: 11.58 ms on val (an exploratory 11.67 on train1);
- expensive detector: 40.19 ms on val (an exploratory 45.59 on train1), per call.

At stride 12 the expensive detector is called on 0.67 times as many frames
as at stride 8. The light detector runs on every frame that is not a call.
Only the detectors were timed; the LK step was not. No net-compute claim is
made.

## What this does not show
- That the light carrier is as good as, or better than, the expensive
  detector at stride 8: the point estimate is about equal, and the pass is
  not robust.
- Anything about other light detectors, configurations, benchmarks, strides
  or adaptive schedules.
- Net compute savings.
- A tracker without a second detector (Ruling 2026-11-09 "Goal 06: a cheap
  detector that only moves existing tracks counts as a carrier").

## Next
Goal 06's answer under its stop rules: one direction passed its gate. The
owner decides how to close Goal 06.
