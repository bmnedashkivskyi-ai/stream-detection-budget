# Outcome: D19 (Goal 13, direction 1), D10 at stride 12 vs LK at stride 4 on DanceTrack val

Date: 2026-12-01 · Status: closed negative (Ledger `Direction-closed`
2026-12-01 "D19 (Goal 13, direction 1): negative, G-0045 failed (G-0046
passed)"); results critique blocking (claims), owner Ruling 2026-12-01
"D19 results critique: claims only with the critic's conditions".

## What was run
- One run, both arms fixed in advance (best of 1, no dev attempts), on
  DanceTrack val, 25 sequences, the third use of the split (D7 and D9
  results on it were known).
- D10: the light carrier (configs/d10_attempt01.json, MobileNetV3-Large-FPN
  light detector on every non-call frame) with the torchvision Faster
  R-CNN R50-FPN v2 detector at a fixed stride of 12, all 12 phases.
- LK: the LK tracker with the same expensive detector at a fixed stride of
  4, all 4 phases. Stride 4 was chosen because, on SportsMOT train cached
  timings, an exploratory diagnostic gave about equal detector time for it
  and D10 (research/goal-13-equal-compute.md).
- Each arm was computed twice by scripts/d19_val.sh, which stops unless the
  A and B CSV and tracker files are byte-identical (scripts/ab_check.sh);
  the run exited 0 with "A == B (both arms)" (research/process-log.md,
  2026-12-01) and wrote results/d19_val_d10.csv and results/d19_val_lk4.csv.

## Gate results (per sequence, 12-phase mean of D10 − 4-phase mean of LK stride 4)

| Gate | Metric | Value | Bar | Verdict |
|---|---|---|---|---|
| G-0045 | HOTA, paired bootstrap 95% CI lower bound | −2.4024564929621866 | > 0 | failed |
| G-0046 | IDSW, mean difference | −31.749999999999996 | ≤ 0 | passed |

Blind recomputes agree to full precision (research/gates/G-0045.toml,
G-0046.toml `[result]`).

## Detector time on DanceTrack val
From `.venv/bin/python research/diagnostics/G-0045_G-0046_critique.py`
(the critic's script), output
research/diagnostics/G-0045_G-0046_critique_output.txt, with the G-0044
definition on the DanceTrack val caches: D10 13.959 ms per frame, LK at
stride 4 10.086 ms per frame (ratio 1.384). Unlike the exploratory
SportsMOT train result that chose stride 4, the two arms did not spend
about the same detector time here. The cache timings come from separate cache runs and are not a
controlled measurement; the trackers' CPU time is not counted.

## Other metrics (not gated; same source)
Mean per-sequence difference D10 − LK stride 4, bootstrap 95% CI:

| Metric | Difference | 95% CI | D10 worse on |
|---|---|---|---|
| HOTA | −1.502 | [−2.402, −0.680] | 20 of 25 |
| DetA | −4.324 | [−5.136, −3.524] | 25 of 25 |
| MOTA | −7.416 | [−9.023, −5.888] | 24 of 25 |
| AssA | −0.261 | [−1.202, +0.645] | 12 of 25 |
| IDF1 | +0.022 | [−1.095, +1.081] | 10 of 25 |
| IDSW | −31.750 | [−42.814, −21.557] | 0 of 25 (fewer switches on all 25) |

D10 made 85.943 expensive calls per sequence on average against 255.830
for LK at stride 4.

## What this licenses
On DanceTrack val (25 sequences, third use), with these detectors, in a
single run fixed in advance, the D10 light carrier at stride 12 did not
show a higher HOTA than LK at stride 4 (G-0045 failed); its HOTA was lower
(mean −1.502, CI [−2.402, −0.680]), an observation, not the gated
direction. It had fewer identity switches on average (G-0046 passed,
−31.75 per sequence, fewer on all 25 sequences), with AssA and IDF1 about
equal (CIs containing 0) and DetA and MOTA worse. On the DanceTrack val
caches D10 also spent more detector time per frame (13.959 against
10.086 ms).

Not licensed:
- that the two arms ran at equal detector time on DanceTrack val;
- "better identity" or "more robust" tracking for D10: only the IDSW count
  is lower;
- why D10 loses on HOTA or has fewer switches: no diagnostic tested a
  cause;
- end-to-end speed, other hardware, strides, detectors or datasets.
