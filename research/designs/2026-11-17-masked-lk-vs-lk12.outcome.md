# Outcome: D14 (Goal 09, direction 1), background-masked LK against plain LK at the same fixed stride 12 on SportsMOT val

Date: 2026-11-18 · Status: G-0029, G-0030 and G-0031 passed on SportsMOT
val (second use of val; blind recomputes equal to full precision). The
results critique is clear (Ledger Ruling 2026-11-18 "Results critique of
G-0029, G-0030 and G-0031: clear"); this note includes what the critic
said a claim must state.

## What was run
- Expensive detector: torchvision Faster R-CNN R50-FPN v2 (COCO person, no
  fine-tuning, no filtering of people SportsMOT does not annotate), called
  on a fixed stride of 12 and averaged over all 12 phases. Both arms use
  the same detector cache and make the same calls on the same frames in
  every one of the 540 (sequence, phase) rows.
- Candidate: the LK tracker of `sdb/track.py` with carrier "lkb" (D13): its
  step drops grid points that move like the background outside the track
  boxes, with configs/d13_attempt01.json (bg_tol 1.0, fg_min 0.25; sha256
  3733d9533811f55ef2b95ba98a8deed19ae8c621c54cff40b9ce0c3320c7444c).
- Comparison: the same LK tracker without the mask, at the same stride 12,
  run by the same script at the same commit (aa06ea7).
- The configuration is the best of 2 D13 dev attempts on SportsMOT train,
  fixed by the owner's Goal 09 Ruling; no dev attempt was run for D14 and
  val was evaluated once per arm.
- Gate data: SportsMOT val, 45 sequences from 13 source videos, second use
  (first: G-0018, G-0019). Dev data: the 45 SportsMOT train sequences. No
  sequence and no source video is shared between them (critic, finding 4).
- Each arm was run twice and the CSVs and tracker files were
  byte-identical (A == B). Both plain LK passes ran without a stop; the
  two masked LK passes were resumed after five host failures in the
  TrackEval evaluation (research/process-log.md); A == B held. The val script refuses to start with uncommitted changes in
  sdb/, scripts/ or configs/; the run metas record a dirty tree, which was
  outside those directories.

## Gate results
- G-0029: lower bound of the 95% paired bootstrap CI (seed 20261117) of the
  per-sequence HOTA difference, masked LK minus LK, both stride 12:
  0.3547681334601786, bar > 0, **passed** (research/gates/G-0029.toml).
- G-0030: mean per-sequence MOTA difference: 1.373733188504682, bar > 0,
  **passed** (research/gates/G-0030.toml).
- G-0031: mean per-sequence IDSW difference: −7.35925925925926, bar ≤ 0,
  **passed** (research/gates/G-0031.toml).

The margins are outside the noise checks the critic ran
(research/diagnostics/G-0029_G-0031_critique.py, output in
research/diagnostics/G-0029_G-0031_critique_output.txt):
- HOTA: bootstrap over the 13 source videos gives a 95% CI lower bound of
  0.275; each of the 12 phases has a positive mean difference (0.30 to
  1.04); 36 of 45 sequences are higher.
- MOTA: higher on 38 of 45 sequences; video-cluster 95% CI [0.380, 2.381].
- IDSW: fewer on 39 of 45 sequences; video-cluster 95% CI [−12.59, −2.44].

## Other metrics on val (critic's script; per-sequence 12-phase means, 45 sequences)
| | Masked LK, stride 12 | LK, stride 12 | Difference [95% CI] |
|---|---|---|---|
| HOTA | 29.224 | 28.594 | +0.630 [+0.355, +0.887] |
| DetA | 26.760 | 26.729 | +0.032 [−0.0045, +0.069] |
| AssA | 33.295 | 31.960 | +1.336 [+0.758, +1.870] |
| MOTA | −151.116 | −152.490 | +1.374 [+0.889, +1.900] |
| IDF1 | 29.839 | 28.900 | +0.939 [+0.523, +1.330] |
| IDSW | 62.152 | 69.511 | −7.359 [−10.108, −4.889] |

(Sequence bootstrap, seed 20261117, 10,000 resamples.)

- The HOTA gain comes from association (AssA); DetA is unchanged within
  the CI, which contains 0.
- Both arms work in a regime where the errors counted by MOTA outnumber
  the GT boxes: mean MOTA about −151 to −152, LK MOTA below 0 on 34 of 45
  sequences. The MOTA gain of +1.37 is under 1% of that level.
- On the dev sequences the configuration was chosen on, the same
  comparison gave an exploratory HOTA difference of +0.66, MOTA +2.32 and
  IDSW −13.75 (research/diagnostics/goal09_dev_vs_lk12_output.txt); the val
  MOTA and IDSW gains are smaller than those exploratory dev figures.

## What this licenses
On SportsMOT val (second use), with this detector at a fixed stride of 12,
the LK tracker whose step drops grid points that move like the background
outside the track boxes (bg_tol 1.0, fg_min 0.25; best of 2 configurations
on SportsMOT train) has higher HOTA (29.2 against 28.6; 95% CI lower bound
of the difference 0.355), higher mean MOTA (−151.1 against −152.5) and fewer
identity switches on average (62.2 against 69.5 per sequence) than the same
LK tracker without the mask. DetA is unchanged within its CI.

It does not license claims about call savings, other strides,
other configurations, detectors or datasets, or camera motion compensation
in general. It makes no compute claim: the masked arm computes background
motion on every frame with tracks from the second frame on, and no timing of the plain LK arm was recorded.
