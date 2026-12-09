# Outcome: D23 (Goal 17, direction 1), RT-DETR as the expensive detector: D10 at stride 12 vs LK at stride 8 and the LK stride curve on DanceTrack train2

Date: 2026-12-09 · Status: all three gates passed; results critique blocking
(claims), decided by Ruling 2026-12-09 "D23 claims: accept the critic's
conditions".

## What was run
- Expensive detector: RT-DETR R50 (PekingU/rtdetr_r50vd at revision
  df939e6…, COCO-only weights, transformers 4.47.1), person class, fp32,
  deterministic; caches built twice per split and compared (MATCH, max box
  difference 0.0 px, max score difference 0.0, on all 20 sequences of train1
  and of train2; data_manifest/README.md, section "RT-DETR R50").
- Score threshold 0.6, pinned on the 20 DanceTrack train1 sequences as the
  best of 5 thresholds (0.3 to 0.7) by mean HOTA of LK with detection on
  every frame. On train1, 0.6 was not separable from 0.5 (LK every frame
  HOTA 0.6 − 0.5: an exploratory +0.445, CI [−0.522, 1.371]).
- Gate data: DanceTrack train2, 20 sequences, its second gate use; Goal 14
  had gated the same comparison there with the Faster R-CNN detector
  (passed), and that result was known when the split was chosen.
- Arms (one run, A and B byte-identical): LK at every frame and strides 4,
  8, 12, 16 (all phases) and D10 (configs/d10_attempt01.json, unchanged, with
  the unchanged MobileNetV3-Large-FPN light detector) at stride 12 (all 12
  phases), all at threshold 0.6.
- Gates committed (bf97a9d) after the pin Ruling and before any RT-DETR
  output on train2; each value recomputed by a blind agent from the gate's
  metric text and the raw files, agreeing to within 1e-6.

## Gate results

| Gate | Quantity (per sequence, paired bootstrap 95% CI over 20 sequences) | Value | Bar | Verdict |
|---|---|---|---|---|
| G-0050 | HOTA, D10 stride 12 − LK stride 8, CI lower bound | 1.475651192171342 | > −1 | passed |
| G-0051 | IDSW, D10 stride 12 − LK stride 8, mean | −12.002083333333335 | ≤ 0 | passed |
| G-0052 | HOTA, LK stride 8 − LK stride 12, CI lower bound | 1.3821916115905037 | > 0 | passed |

## Other metrics from the gate run (not gated)
From `.venv/bin/python research/diagnostics/d23_reported.py` (seed
20261208):

| D10 stride 12 − LK stride 8 | Mean | 95% CI |
|---|---|---|
| HOTA | +2.176 | [1.476, 2.875] |
| DetA | +1.514 | [0.564, 2.448] |
| AssA | +1.892 | [1.326, 2.478] |
| MOTA | +1.924 | [0.192, 3.842] |
| IDSW per sequence | −12.002 | [−17.898, −6.662] |

D10 stride 12 was above LK stride 8 in HOTA on 17 of the 20 sequences.

LK stride curve on train2 (mean HOTA; expensive calls per sequence): every
frame 33.19 (1003.85), stride 4 30.53 (251.71), stride 8 27.20 (126.36),
stride 12 25.08 (84.57), stride 16 23.59 (63.68); D10 stride 12 29.37
(84.57). Only the stride 8 → 12 step is gated (G-0052); the other points
are reported. LK stride 8 − stride 12 IDSW: +1.177, CI [−2.819, 5.350].

## What the result does and does not show (results critique)
- Threshold: best of 5 on train1, and the result holds only at the pinned
  0.6; no train2 run exists at 0.5.
- Calls, not compute: D10 at stride 12 makes the same number of expensive
  RT-DETR calls as LK at stride 12, a third fewer than LK at stride 8, but
  it also runs its light detector on 220,627 of 240,924 sequence-phase
  frames (91.6%). The result supports "fewer expensive calls", not less
  compute or time; no timing was measured.
- Replication, not independent evidence: on the same 20 train2 sequences
  the Faster R-CNN result of Goal 14 was D10 stride 12 − LK stride 8 HOTA
  +1.816, CI [1.078, 2.564]; the per-sequence differences of the two
  detectors correlate (r = 0.835). The mean HOTA of the gated arms barely
  changed with RT-DETR (D10 stride 12 29.09 → 29.37, LK stride 8
  27.27 → 27.20), so the result does not show that the stronger detector
  improved the pipeline at strides 8 to 12.

## Scope
RT-DETR R50 at threshold 0.6, D10's configuration and light detector
unchanged, DanceTrack train2, strides 12 and 8 for the D10 comparison and
8 and 12 for the curve gate, one run. Not covered: other detectors or
thresholds, other data, the rest of the stride curve as a gated claim,
compute or time.
