# Outcome: D16 (Goal 11, direction 1), one OpenCV single-object tracker per track as the carrier at fixed stride 12

Date: 2026-11-28 · Status: closed negative on the dev pin rule (Ledger
`Direction-closed` 2026-11-28 "D16 (Goal 11, direction 1): negative on the
dev pin rule"); 3 of 3 attempts run, none pinned.

## What was run
- Three attempts, each on all 45 SportsMOT train sequences.
- Expensive detector: torchvision Faster R-CNN R50-FPN v2 (COCO person),
  on a fixed stride of 12, averaged over the 12 phases.
- Carrier "sot" of `sdb/track.py`, between calls: every track carries one
  OpenCV tracker.
  - At a call, matched and new tracks get a fresh tracker initialised on
    the detection box.
  - On every frame, each tracker updates. The box is taken if the update
    succeeds, the box is at least 2 × 2 px and the tracking score is ≥
    min_score.
  - Otherwise the box stays and the tracker is re-initialised on it.
- The three configurations:
  - attempt 01: VitTrack, min_score 0.0;
  - attempt 02: VitTrack, min_score 0.5;
  - attempt 03: NanoTrack, min_score 0.0, the owner's choice
    (research/designs/2026-11-25-sot-carrier.iterations.md).
- Each attempt was computed twice and accepted only when its CSV and
  tracker files were byte-identical.
- The comparison is the D10 light-detector carrier on the same sequences
  and calls (results/d15_dev_d10.csv).
- No D16 run was made on MOT17 train, and G-0035, G-0036 and G-0037 have no
  result.

## Dev pin result (exploratory, 45 train sequences, not gate evidence)
- Source: `python -m sdb.gate_stats proxy-d16 results/d15_dev_d10.csv
  results/d16_dev_attemptNN.csv`.
- Each per-sequence difference is the "sot" 12-phase mean minus the D10
  12-phase mean.
- The pin rule needs all three:
  - HOTA paired bootstrap 95% CI lower bound > 0 (seed 20261125);
  - mean MOTA difference > 0;
  - mean IDSW difference ≤ 0.

| Attempt | Configuration | HOTA CI lower | MOTA mean diff | IDSW mean diff | pin_ok |
|---|---|---|---|---|---|
| 01 | vit, min_score 0.0 | an exploratory +0.70 | an exploratory +6.31 | an exploratory +15.10 | False |
| 02 | vit, min_score 0.5 | an exploratory −1.50 | an exploratory +1.19 | an exploratory +15.48 | False |
| 03 | nano, min_score 0.0 | an exploratory +1.20 | an exploratory +5.38 | an exploratory +4.03 | False |

Every attempt failed the IDSW condition. Attempts 01 and 03 held the HOTA
and MOTA conditions; attempt 02 held the MOTA condition only.

## Against the D10 carrier (exploratory, same 45 sequences)
Means of the per-sequence phase means. Sources:
`research/diagnostics/d16_attempt_diag.py`, with outputs
`research/diagnostics/d16_attempt01_diag_output.txt`, `…02…` and `…03…`.

| Arm | HOTA | DetA | AssA | MOTA | IDF1 | IDSW |
|---|---|---|---|---|---|---|
| D10 (dev base) | an exploratory 25.51 | an exploratory 21.34 | an exploratory 32.62 | an exploratory −248.36 | an exploratory 23.85 | an exploratory 74.56 |
| sot 01 | an exploratory 26.85 | an exploratory 22.18 | an exploratory 34.25 | an exploratory −242.06 | an exploratory 25.46 | an exploratory 89.66 |
| sot 02 | an exploratory 24.95 | an exploratory 21.14 | an exploratory 31.65 | an exploratory −247.17 | an exploratory 22.79 | an exploratory 90.04 |
| sot 03 | an exploratory 27.21 | an exploratory 21.73 | an exploratory 35.80 | an exploratory −242.99 | an exploratory 26.54 | an exploratory 78.59 |

**Attempt 03 against D10** (mean difference, then the count of sequences
where attempt 03 is better):
- HOTA: an exploratory +1.70, higher on 39 of 45 sequences.
- AssA: an exploratory +3.18, higher on 38 of 45.
- MOTA: an exploratory +5.38, higher on 45 of 45.
- IDF1: an exploratory +2.70, higher on 40 of 45.
- IDSW: an exploratory +4.03, fewer on 16 of 45.

**Attempt 01 against D10:** MOTA was higher on an exploratory 45 of 45
sequences, and IDSW was fewer on an exploratory 7 of 45.

These dev numbers come from the sequences the configurations were tried on.
With 3 configurations run, they are the best of 3 on dev, not a held-out
estimate.

## What was seen about the IDSW failure (exploratory)
**Attempt 01, score diagnostic.** Source:
`research/diagnostics/d16_score_diag.py`, output
`research/diagnostics/d16_score_diag_output.txt`; 4 train sequences, phase 0.
- Of an exploratory 264,726 tracker updates, an exploratory 1,022 moved the
  box from one ground-truth person to another (IoU ≥ 0.5 before and after).
- Scores below 0.5 held an exploratory 54% of those moves.

**Attempt 02's threshold.**
- It froze an exploratory 17.5% of updates.
- Across sequences, the share frozen correlated with the IDSW change from
  attempt 01 to 02 (an exploratory r = 0.682, Pearson over the 45
  sequences; research/diagnostics/d16_frozen_corr.py, output
  research/diagnostics/d16_frozen_corr_output.txt).
- On 7 of the 8 sequences where an exploratory 25–40% of updates were
  frozen, IDSW rose sharply from attempt 01 (by an exploratory +30 to
  +125).

**Attempt 03 (NanoTrack, no threshold).**
- Its mean IDSW difference was an exploratory +4.03, against an exploratory
  +15.10 for VitTrack without a threshold.
- No diagnostic was run on why it switches identities less.

## What this licenses
On the 45 SportsMOT train sequences (dev), with this detector at a fixed
stride of 12, none of the 3 configurations tried for the per-track OpenCV
tracker carrier met the dev pin rule against the D10 carrier: each had more
identity switches on average than D10.

Not licensed:
- any claim about MOT17;
- a claim that the carrier is better or worse than D10 in general;
- why the trackers switch identities: the diagnostics above are
  exploratory: the score diagnostic covers 4 sequences at phase 0, and the
  frozen-share correlation is across the 45 dev sequences and does not
  test a cause;
- anything about compute: the "sot" arms' mean per-frame `flow_ms` was
  an exploratory 333.74 to 432.76 ms, against an exploratory 68.05 ms for
  D10's LK step (its light-detector inference and snap are not timed), so
  the two are not a cost comparison; neither was a tested quantity.
