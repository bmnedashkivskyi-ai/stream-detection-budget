# Outcome: D10 (Goal 07, direction 1), ambiguity-gated light-detector carrier at fixed stride 12 on SportsMOT

Date: 2026-11-12 · Status: G-0018 and G-0019 passed on SportsMOT val (first
use of val; blind recomputes equal). The results critique found both
results robust to the noise checks it ran and blocked claims on wording
only (Ledger Ruling 2026-11-12 "Results critique of G-0018 and G-0019:
blocking (claims)"). This note uses the critic's wording, as the owner
decided (Ruling 2026-11-12 "Owner accepts the critic's wording for G-0018
and G-0019").

## What was run
- Expensive detector: torchvision Faster R-CNN R50-FPN v2 (COCO person, no
  fine-tuning, no filtering of people SportsMOT does not annotate, OC-092),
  called on a fixed stride of 12 and averaged over all 12 phases.
- Light detector: torchvision Faster R-CNN MobileNetV3-Large-FPN (COCO
  person), cached on every frame. Between calls, D9's step moves each
  track to a matched light box (IoU ≥ 0.5, light score ≥ 0.5). D10 adds a
  veto: a match is skipped when another track overlaps the light box, or
  another light box overlaps the track, at IoU ≥ 0.3 (amb_iou). On val the
  veto skipped 853,911 of 4,466,292 matched pairs (0.191; an exploratory 0.189
  on dev).
- The light detector only moves existing tracks. Births, removal and
  association at calls are those of the LK tracker in `sdb/track.py`.
- One configuration was tried (configs/d10_attempt01.json): a single
  pre-pinned attempt, 1 of the 10 budgeted. It met the owner's pin rule on
  dev on its first attempt (Ruling 2026-11-12 "D10 attempt 01 pinned for
  G-0018 and G-0019 on SportsMOT val").
- Comparison: the LK tracker at a fixed stride of 8 (8-phase mean), run by
  the same script at the same commit (results/d10_val_lk.csv).
- Gate data: SportsMOT val, 45 sequences, first use. Dev data: the 45
  SportsMOT train sequences. No sequence and no source video is shared
  between them (critic, finding 4).
- Every cache and run was computed twice and was byte-identical, or
  within compare_dets tolerances for the caches. The candidate's second
  pass on val was resumed after a host failure (process-log); A == B held.

## Gate results
- G-0018: lower bound of the 95% paired bootstrap CI (seed 20261110) of the
  per-sequence HOTA difference, candidate at stride 12 minus LK at stride 8:
  −0.15093653766785042, bar > −1, **passed** (research/gates/G-0018.toml).
- G-0019: mean over the 45 sequences of the per-sequence IDSW difference,
  candidate minus LK stride 8: −3.7425925925925925 (exactly −2021/540),
  bar ≤ 0, **passed** (research/gates/G-0019.toml).

So HOTA is not worse than LK stride 8 by more than 1 point. It is not
shown to be better: the point estimate is +0.20 with 95% CI [−0.15,
+0.57], and 20 of 45 sequences are negative. On dev the same point
estimate was an exploratory −0.36, so it should not be read as a gain.

The margin of G-0018 is outside the noise. The checks the critic ran all
stay above −1 (research/diagnostics/G-0018_G-0019_critique.py, output in
research/diagnostics/G-0018_G-0019_critique_output.txt):
- t-based lower bound −0.17;
- dropping any one sequence: lowest bootstrap lower bound −0.20;
- 200 other bootstrap seeds: lower bounds −0.162 to −0.136;
- bootstrap over the 13 source videos: −0.32.

On average there are fewer identity switches per sequence: 63.2 against
66.9 (about 5.6% fewer; 95% CI of the difference [−5.62, −2.00]). This
holds on average, not per sequence: the candidate has more switches than
LK stride 8 on 16 of 45 sequences.

## Other metrics on val (critic's script; per-sequence means, 45 sequences)
| | Gated light carrier, stride 12 | LK stride 8 | Difference [95% CI] |
|---|---|---|---|
| HOTA | 30.66 | 30.45 | +0.20 [−0.15, +0.57] |
| DetA | 27.74 | 28.04 | −0.30 [−0.563, −0.001] |
| AssA | 35.40 | 34.58 | +0.82 [+0.27, +1.37] |
| MOTA | −150.03 | −146.77 | −3.26 [−4.03, −2.51] |
| IDF1 | 30.46 | 30.27 | +0.19 [−0.10, +0.48] |
| IDSW | 63.17 | 66.92 | −3.74 [−5.62, −2.00] |

- The HOTA comes from association (AssA). Detection is worse: DetA on 36
  of 45 sequences, MOTA on 42 of 45.
- Both arms work in a regime where the errors counted by MOTA (misses,
  false positives and switches) outnumber the GT boxes: HOTA about 30,
  mean MOTA about −150, MOTA below 0 on 34 of 45 sequences in each arm.
  A check on 5 train sequences (R50 score ≥ 0.5, IoU ≥ 0.5, detections
  on the same frame as the GT) gave an exploratory R50 recall of 0.88–0.99
  and precision of 0.13–0.51 against SportsMOT GT
  (research/diagnostics/d10_det_precision_output.txt). This is consistent
  with the COCO detector finding people SportsMOT does not annotate; that
  cause was not tested. Both arms use the
  same R50 detections, so the comparison is fair. But the result holds in
  this regime only; these IDSW and MOTA values are not comparable to
  published SportsMOT numbers, and a player-only detector could behave
  differently.

## Compute
Mean ms per frame, frame 1 excluded, pooled over frames, batch 1, RTX
4070 Ti, from the caches' timing (data_manifest/README.md, exploratory;
other jobs shared the host while the val caches were made):
- light detector: an exploratory 12.39 ms on val (an exploratory 12.05 on
  train);
- expensive detector: an exploratory 43.13 ms on val (an exploratory 61.77
  on train), per call.

At stride 12 the expensive detector is called 0.67 times as often as at
stride 8 (2288.75 against 3410.6 calls, sums of per-sequence means). The
light detector runs on every frame that is not a call. Only the detectors
were timed; the tracker step was not. No compute claim is made.

## What this does not show
- That the gated carrier is better than LK stride 8, or more robust
  overall: HOTA is about equal and MOTA and DetA are worse.
- Fewer identity switches on every sequence.
- Anything on DanceTrack, with other light detectors, other veto
  thresholds, other strides or adaptive schedules, or with a detector
  that only finds annotated players.
- Net compute savings.

## Next
Goal 07 has K = 2 directions; this is direction 1 and it passed both
gates. The owner decides whether to close Goal 07 or open direction 2.
