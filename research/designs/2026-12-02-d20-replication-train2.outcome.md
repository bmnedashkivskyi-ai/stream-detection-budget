# Outcome: D20 (Goal 14, direction 1), D10 at stride 12 vs LK at stride 8 on DanceTrack train2

Date: 2026-12-02 · Status: both gates passed; results critique blocking
(claims), Ruling 2026-12-02 "D20 results critique: claims only with the
critic's conditions".

## What was run
- One run, both arms fixed in advance (best of 1, no dev attempts), on
  DanceTrack train2, 20 sequences and 20,077 frames, the first use of the
  split; no sequence is shared with the dev sequences, with train1 or with
  DanceTrack val.
- D10: the light carrier (configs/d10_attempt01.json, attempt 1 of N = 10
  on SportsMOT train, MobileNetV3-Large-FPN light detector on every
  non-call frame) with the torchvision Faster R-CNN R50-FPN v2 detector at
  a fixed stride of 12, all 12 phases.
- LK: the LK tracker with the same expensive detector at a fixed stride of
  8, all 8 phases; the Goal 07 comparator.
- Each arm was computed twice by scripts/d20_train2.sh, which stops unless
  the A and B CSV and tracker files are byte-identical; the run exited 0
  with "A == B (both arms)" and wrote results/d20_train2_d10.csv and
  results/d20_train2_lk8.csv. Both arms used the same commit and the same
  expensive-detector caches.

## Gate results (per sequence, 12-phase mean of D10 − 8-phase mean of LK stride 8)

| Gate | Metric | Value | Bar | Verdict |
|---|---|---|---|---|
| G-0047 | HOTA, paired bootstrap 95% CI lower bound | 1.0910399749951183 | > −1 | passed |
| G-0048 | IDSW, mean difference | −16.620833333333337 | ≤ 0 | passed |

Blind recomputes agree to full precision (research/gates/G-0047.toml,
G-0048.toml `[result]`).

## Other metrics (not gated)
From `.venv/bin/python research/diagnostics/d20_reported_metrics.py`
(output research/diagnostics/d20_reported_metrics_output.txt). Mean
per-sequence difference D10 − LK stride 8, bootstrap 95% CI (seed
20261202):

| Metric | Difference | 95% CI | D10 lower on |
|---|---|---|---|
| HOTA | +1.816 | [1.091, 2.541] | 3 of 20 |
| AssA | +1.742 | [1.099, 2.482] | 3 of 20 |
| IDF1 | +1.920 | [1.116, 2.758] | 3 of 20 |
| DetA | +0.717 | [−0.152, 1.575] | 7 of 20 |
| MOTA | −0.014 | [−1.973, 1.960] | 13 of 20 |
| IDSW | −16.621 | [−22.211, −11.385] | 20 of 20 (fewer switches on all 20) |

LK at stride 8 had 147.500 switches per sequence on average and D10
130.879, a ratio of 0.887. Summed over the 20 sequences (phase means),
D10 made 1691.42 expensive calls against 2527.12 for LK at stride 8 (ratio
0.669), and it ran the light detector on 18,385.6 of the 20,077 frames
(critic's script, research/diagnostics/G-0047_G-0048_critique_output.txt).
No timing compares the two arms.

## What this licenses
On DanceTrack train2 (20 sequences, first use), with these detectors, in a
single run fixed in advance, the D10 light carrier at stride 12 was not
worse than LK at stride 8 by more than one HOTA point (G-0047 passed, CI
lower bound 1.091) and had fewer identity switches on average (G-0048
passed, −16.62 per sequence, fewer on all 20 sequences). Both bars that
D10 passed on SportsMOT val in Goal 07 (G-0018, G-0019) also passed here,
on a different domain (dancers rather than sports). Its mean HOTA was
higher (+1.816, CI [1.091, 2.541]): an observation, not the gated
direction. AssA and IDF1 were higher (CIs above 0); DetA (+0.717, CI
[−0.152, 1.575]) and MOTA (−0.014, CI [−1.973, 1.960]) show no detected
difference.

The same configuration failed against LK at stride 4 on DanceTrack val in
Goal 13 (G-0045: D10 did not show a higher HOTA; mean −1.502), and Goal 14
used the Goal 07 comparator after that result was known.

Not licensed:
- any cost, speed or detector-call saving: D10 runs the light detector on
  about 92% of frames, and no timing compares the arms;
- "better tracking" in general: MOTA and DetA show no detected difference;
- that D10 beats LK at strides below 8 (it did not at stride 4 on
  DanceTrack val);
- why the association gain arises: no diagnostic tested a cause;
- other hardware, strides, detectors or datasets.
