# Outcome: D28 (Goal 22), D10 with RT-DETR boxes in place of the light detector's, on the three external sets

Date: 2026-12-27 · Status: closed; exploratory, no gates. By the decision
rule fixed before the run (OC-205) the outcome is "sufficient" on
PersonPath22 and on Caltech Pedestrians; under the owner's Ruling of
2026-12-27 "D28 claims: accept the critic's conditions" that outcome does
not show that the light detector causes the contrast between the datasets.

## What was run
- D10rt: D10 attempt 1 at stride 12, all 12 phases, with the light
  detector's boxes replaced by RT-DETR R50's at 0.6 (the expensive
  detector's own cache; configs/d28_light_rtdetr.json differs from
  configs/d10_attempt01.json only in light_model and light_score). Every
  other argument as the original D10 run (checked on the run metas;
  MOTSynth's original run also had `--resume`, which a fresh run does not
  need). On
  Goal 18's 40 PersonPath22 videos (key frames, amodal boxes), Goal 20's 40
  MOTSynth videos and Goal 21's 40 Caltech Pedestrians videos (every
  frame), each run twice with byte-identical outputs
  (scripts/d28_substitute.sh; runs/d28_run.out). One attempt, one
  threshold.
- Per-video recall and precision of the light detector (0.5) and RT-DETR
  (0.6) against the scored GT, one-to-one matching at IoU ≥ 0.5, by GT
  height (research/diagnostics/d28_detector_quality.py).
- All 120 videos had been used by earlier gates, so the Goal is
  exploratory; the rule was committed on 2026-12-25, before the run on
  2026-12-27, but D10's, LK every frame's and LK stride 8's results on
  these videos were known when it was fixed.

## Decision rule (OC-205)
From research/diagnostics/d28_reported_output.txt (seed 20261225; paired
bootstrap over the 40 videos of each set). S = D10rt − D10 stride 12,
G = D10rt − LK stride 8 (HOTA).

| Set | S, mean [95% CI] | G, mean [95% CI] | Outcome |
|---|---|---|---|
| PersonPath22 | +2.256 [1.892, 2.665] | +1.409 [0.949, 1.953] | sufficient |
| Caltech | +1.663 [1.287, 2.049] | −0.055 [−0.227, 0.130] | sufficient |
| MOTSynth (control) | +1.964 [1.665, 2.300] | +2.700 [2.061, 3.452] | — |

Both failing sets are "sufficient" by rule OC-205.

## What the result does and does not show (results critique)
- With RT-DETR's boxes on every non-call frame, D10 at stride 12 is not
  more than 1 HOTA point below LK at stride 8 on these PersonPath22 and
  Caltech videos. D10rt is a diagnostic arm, not a usable one: it uses the
  expensive detector's boxes on every frame, and its HOTA is close to LK
  with detection on every frame (D10rt − LK every frame +0.251
  [−0.526, 1.039] on PersonPath22, +0.584 [0.157, 1.055] on Caltech). No
  cost is claimed.
- The light-box penalty S is the same on the three sets within noise
  (PersonPath22 − MOTSynth +0.292 [−0.193, 0.806], Caltech − MOTSynth
  −0.301 [−0.806, 0.197]; unpaired bootstrap,
  research/diagnostics/d28_posthoc_output.txt), so it does not explain why
  D10 passed on MOTSynth and failed on the other two. Post hoc, and
  hypothesis-generating on used data: the contrast follows how much LK
  loses from detection on every frame to stride 8 on each set (LK every −
  LK stride 8: +5.036 [3.754, 6.479] on MOTSynth, +1.158 [0.228, 2.198] on
  PersonPath22, −0.639 [−1.145, −0.170] on Caltech, where LK every frame is
  below LK stride 8).
- Per-video light recall correlates with RT-DETR's recall (Spearman
  0.904, 0.953 and 0.959 on PersonPath22, MOTSynth and Caltech;
  research/diagnostics/d28_posthoc_output.txt), so it is not a measure of
  the light model alone, and on Caltech light recall and D10 − LK stride 8 correlate
  negatively (Spearman −0.555).
- RT-DETR at 0.6 does not have higher recall than the light detector on
  PersonPath22 (0.343 against 0.403, pooled) or MOTSynth (0.329 against
  0.349); its precision is higher (0.929 against 0.749; 0.968 against
  0.776). The substitution also makes the boxes on non-call frames come
  from the same model and threshold as those on call frames; the gain is
  larger in AssA than in DetA (PersonPath22 +2.846 against +1.878; Caltech
  +2.572 against +1.058). The arm does not separate detector quality from
  this consistency.
- Below 50 px neither detector finds pedestrians on PersonPath22 or
  MOTSynth (recall at most 0.009), and on Caltech both find few (0.124
  light, 0.135 RT-DETR); small-pedestrian recall is not tested as an
  explanation.
- On Caltech precision is low for both detectors (light 0.422, RT-DETR
  0.686), which may reflect the GT (people not annotated, crowd boxes) as
  much as the light model; not examined.
- One configuration, one threshold (N = 1), after Goal 19's sweep of the
  light threshold (0.3–0.7) on PersonPath22.
- Compute: the run took 2 h 52 min of wall time with 4 workers (about 11.5
  worker-hours), against a Design Note estimate of under 4 CPU-hours and a
  Goal budget of 12 CPU-hours; actual CPU time was not measured.

## Scope
RT-DETR R50 at 0.6, D10 attempt 1 with only its light boxes replaced in
D10rt, the 120 videos of Goals 18, 20 and 21, one run, exploratory on used
data. Not covered: other light detectors or thresholds, the source of
Caltech's low precision, why LK's stride loss differs between the sets,
cost or time.
