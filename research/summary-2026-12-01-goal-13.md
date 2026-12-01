# Summary: Goal 13, the D10 light carrier at stride 12 vs LK at stride 4 on DanceTrack val

Date: 2026-12-01 · Status: Goal 13 closed negative within the tested scope
(Ledger Goal-closed 2026-12-01). Continues
research/summary-2026-12-01-goals-06-12.md.

## The question
Goal 07 found that the D10 light carrier at a fixed stride of 12 kept HOTA
within the non-inferiority bound of LK at stride 8 with fewer expensive
calls, and Goal 12 put D10's detector time above LK stride 8 by exploratory
cached timings. Goal 13 asked the remaining question: at about the same
detector time per frame, is it better to spend it on a light detector
between expensive calls or on more expensive calls? Stride 4 for LK was
chosen because, on SportsMOT train cached timings, an exploratory
diagnostic gave about equal detector time for it and D10
(research/goal-13-equal-compute.md).

## What was run
One direction (D19), both arms fixed in advance, one run on DanceTrack val
(25 sequences, third use of the split; MOT17 train and SportsMOT val were
ruled out because D10's results on them were already known): the D10
carrier (configs/d10_attempt01.json) with the torchvision Faster R-CNN
R50-FPN v2 detector at stride 12 against the LK tracker with the same
detector at stride 4.

## Gates (per sequence, 12-phase mean of D10 − 4-phase mean of LK stride 4)

| Gate | Metric | Value | Bar | Verdict |
|---|---|---|---|---|
| G-0045 | HOTA, paired bootstrap 95% CI lower bound | −2.4024564929621866 | > 0 | failed |
| G-0046 | IDSW, mean difference | −31.749999999999996 | ≤ 0 | passed |

Blind recomputes agree (research/gates/G-0045.toml, G-0046.toml).

## Reading (in the critic's wording, accepted by the owner)
From research/designs/2026-12-01-equal-time-d10-vs-lk4.outcome.md (claim
audit clear):
- D10 did not show a higher HOTA than LK at stride 4; its HOTA was lower
  (mean −1.502, CI [−2.402, −0.680], lower on 20 of 25 sequences), an
  observation, not the gated direction.
- It had fewer identity switches on average (−31.75 per sequence, fewer on
  all 25), with AssA and IDF1 about equal (CIs containing 0) and DetA and
  MOTA worse.
- On the DanceTrack val caches D10 spent 13.959 ms of detector time per
  frame against 10.086 ms for LK at stride 4, so the two arms did not run
  at about the same detector time on this split.

## What this adds to the line of work
On DanceTrack val, with these detectors, spending detector time on the
light detector between expensive calls did not give a higher HOTA than
spending it on expensive calls at stride 4. Nothing is shown about
end-to-end speed (the trackers' CPU time was not counted), other
hardware, strides, detectors or datasets.

## Data use after Goal 13
DanceTrack val 3 uses (G-0015, G-0017, G-0045/G-0046); SportsMOT val 3
uses; MOT17 train 1 use.
