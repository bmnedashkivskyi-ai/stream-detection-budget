# Outcome: D18 (Goal 12, direction 1), the D10 light carrier with the light detector on one frame per interval, at fixed stride 12, against LK at stride 8

Date: 2026-12-01 · Status: closed negative on the dev pin rule (Ledger
`Direction-closed` 2026-12-01 "D18 (Goal 12, direction 1): negative on the
dev pin rule"); 3 of 3 attempts run, none pinned.

## What was run
- Expensive detector: torchvision Faster R-CNN R50-FPN v2 (COCO person) at
  a fixed stride of 12, all 12 phases. Light detector: MobileNetV3-Large-FPN
  (COCO person), cached.
- Carrier "lights" of `sdb/track.py`: the D10 carrier
  (configs/d10_attempt01.json) whose light-box snap runs only on the
  non-call frames at one fixed offset after each call (`light_at`); LK
  alone on the other non-call frames.
- Attempts, one change each, one light frame per 12-frame interval:
  - attempt 01: frame 6 after each call;
  - attempt 02: frame 9;
  - attempt 03: frame 4.
- Each attempt ran on all 45 SportsMOT train sequences, was computed twice
  and was accepted only when its CSV and tracker files were byte-identical.
- Comparison: LK at stride 8, all 8 phases (results/d10_dev_base.csv).
- No D18 run was made on MOT17 train, and G-0041, G-0042 and G-0044 have no
  result.

## Dev pin result (exploratory, 45 train sequences, not gate evidence)
Source: `.venv/bin/python -m sdb.gate_stats proxy-d18 results/d10_dev_base.csv
results/d18_dev_attemptNN.csv`. The pin rule needs all three: HOTA paired
bootstrap 95% CI lower bound > −1 (seed 20261125); mean IDSW difference ≤ 0;
mean detector time per frame below LK stride 8's (expensive calls and light
frames times the SportsMOT train caches' per-sequence mean ms per frame).

| Attempt | Light frame | HOTA CI lower | IDSW mean diff | Detector ms per frame (LK stride 8: an exploratory 8.35) | pin_ok |
|---|---|---|---|---|---|
| 01 | 6 | an exploratory −1.13 | an exploratory +0.85 | an exploratory 6.61 | False |
| 02 | 9 | an exploratory −1.23 | an exploratory +2.46 | an exploratory 6.60 | False |
| 03 | 4 | an exploratory −1.20 | an exploratory +0.12 | an exploratory 6.62 | False |

Every attempt failed the HOTA condition and the IDSW condition, and held
the time condition.

## Against LK at stride 12 and the D10 carrier (exploratory, same 45 sequences)
Source: `.venv/bin/python research/diagnostics/d18_attempt_diag.py NN`,
outputs research/diagnostics/d18_attempt01_diag_output.txt, `…02…`, `…03…`.
Mean differences of the per-sequence phase means:

| Attempt | HOTA vs LK stride 12 | HOTA vs D10 | IDSW vs LK stride 12 | IDSW vs D10 |
|---|---|---|---|---|
| 01 | an exploratory +0.424 | an exploratory −0.634 | an exploratory −1.750 | an exploratory +4.961 |
| 02 | an exploratory +0.322 | an exploratory −0.735 | an exploratory −0.135 | an exploratory +6.576 |
| 03 | an exploratory +0.351 | an exploratory −0.706 | an exploratory −2.474 | an exploratory +4.237 |

On these dev sequences, one light frame per interval gave HOTA between LK
at stride 12 and the D10 carrier, which runs the light snap on every
non-call frame. Snap pairs per light frame were an exploratory 16.36,
15.65 and 16.88 for attempts 01, 02 and 03. With 3 configurations run,
these are the best of 3 on dev, not a held-out estimate.

## What this licenses
On the 45 SportsMOT train sequences (dev), with these detectors and the
expensive one at a fixed stride of 12, none of the 3 configurations tried
for the D10 carrier with one light frame per interval met the dev pin rule
against LK at stride 8: each had a HOTA CI lower bound below −1 and more
identity switches on average than LK at stride 8.

Not licensed:
- any claim about MOT17;
- a claim about two or more light frames per interval, or about other
  snap settings: neither was tried;
- why the single snap falls short: no diagnostic tested a cause;
- anything about end-to-end speed: the detector times are cached
  per-frame timings on one machine, and the LK step was not counted.
