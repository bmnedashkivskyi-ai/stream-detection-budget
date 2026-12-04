# Outcome: D21 (Goal 15, direction 1), live end-to-end time per frame, D10 at stride 12 vs LK at stride 8 on DanceTrack train2 frames

Date: 2026-12-04 · Status: G-0049 failed; results critique blocking
(claims), Ruling 2026-12-04 "D21 results critique: claims only with the
critic's conditions".

## What was run
- One timing run (scripts/d21_e2e.sh at commit 646d573, 1 h 14 min, not
  resumed) on the frames of the 20 DanceTrack train2 sequences (20,077
  frames), no labels. train2 is not fresh data: it was the gate data of
  G-0047 and G-0048 (Goal 14), whose results picked this pairing.
- Phase 0 of each stride, batch 1, one process, detector stage then
  tracker stage (serial), one RTX 4070 Ti under WSL2, torch's default
  (non-deterministic) detector settings (Ruling 2026-12-03, amends
  OC-160).
- Arms: D10 (configs/d10_attempt01.json, light detector on every non-call
  frame t ≥ 2) at stride 12 and LK at stride 8, 3 repeats each in
  alternating order, per-sequence median; LK at strides 4 and 12 and with
  the detector on every frame, 1 repeat each, descriptive only.
- Both arms fixed in advance (best of 1); two harness checks on 2 train1
  dev sequences before the run, from which no timing value was read.
- The harness stops with a non-zero exit and writes no row for a
  sequence whose checks fail (tracker output of every gated repeat
  byte-identical to the D20 phase-0 files, live boxes within 0.01 px and
  1e-4 of the caches, calls and light frames as scheduled); the run wrote
  all 180 rows.

## Gate result

| Gate | Metric | Value | Bar | Verdict |
|---|---|---|---|---|
| G-0049 | end-to-end ms per frame, D10 − LK stride 8, paired bootstrap 95% CI upper bound | 10.75822463844893 | < 0 | failed |

The blind recompute agrees to full precision (research/gates/G-0049.toml
`[result]`). D10 at stride 12 did not show less end-to-end time per frame
than LK at stride 8.

## Measured differences (not gated)
From research/diagnostics/d21_reported_times_output.txt and
research/diagnostics/G-0049_critique_output.txt; per sequence D10 − LK
stride 8, mean over the 20 sequences, bootstrap 95% CI (seed 20261203):

| Part | Difference, ms per frame | 95% CI |
|---|---|---|
| End to end | +10.395 | [10.032, 10.758] |
| End to end without decode | +8.863 | [8.642, 9.114] |
| Detector forward | +8.474 | [8.320, 8.680] |
| Decode (JPEG read and GPU decode) | +1.533 | [1.297, 1.772] |
| Tracker (whole run_sequence) | +0.394 | [0.240, 0.584] |

In this setup, D10 took 10.395 ms per frame more than LK at stride 8 on
average, and more on all 20 sequences. Most of the difference is
detector time: D10 ran the light detector on 18,391 of the 20,077 frames
and the expensive detector on 1,686, against 2,522 expensive calls for LK
at stride 8. The decode is counted twice on detector frames (GPU here and
CPU inside the tracker), which counts against D10; without the decode the
difference is still +8.863 ms per frame.

## Per-arm parts (descriptive)
Mean over sequences of ms per frame (gated arms: per-sequence medians of
3 repeats). The tracker column includes a second, CPU-side read and
decode of every frame that a real pipeline would share with the
detector's decode, so the totals are not deployment costs and no ratio
of them is given.

| Arm | Detector forward | Decode | Tracker (incl. CPU frame decode) | Expensive calls | Light frames |
|---|---|---|---|---|---|
| LK, every frame | 39.729 | 1.828 | 9.422 | 20,077 | 0 |
| LK, stride 4 | 10.133 | 0.459 | 9.949 | 5,025 | 0 |
| LK, stride 8 | 5.248 | 0.232 | 10.416 | 2,522 | 0 |
| LK, stride 12 | 3.592 | 0.156 | 10.919 | 1,686 | 0 |
| D10, stride 12 | 13.721 | 1.765 | 10.810 | 1,686 | 18,391 |

## What this licenses
On the frames of the 20 DanceTrack train2 sequences, on one RTX 4070 Ti
under WSL2, batch 1, one process, phase 0, with torch's default detector
settings, the D10 carrier at stride 12 did not show less end-to-end time
per frame than LK at stride 8 (G-0049 failed, CI upper bound 10.758 ms
per frame). The measured difference in this setup was +10.395 ms per
frame, mostly detector time.

Not licensed:
- that D10 is slower in general, or by a factor: no gate was committed in
  that direction, and the per-arm totals include a duplicate CPU decode;
- other hardware, batching, pipelined or decode-once deployments, other
  phases, strides or datasets, deterministic mode, energy;
- anything about accuracy (Goal 14 covers it on the same frames).
