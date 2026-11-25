# Outcome: D15 (Goal 10, direction 1), D10 light carrier with the background-masked LK step against the D10 carrier alone at the same fixed stride 12 on SportsMOT val

Date: 2026-11-25 · Status: negative. G-0032 (HOTA) failed; G-0033 (MOTA) and
G-0034 (IDSW) passed. SportsMOT val, third use. Blind recomputes equal to full
precision. The results critique was blocking for claims (Ledger Ruling
2026-11-25 "Results critique of G-0032, G-0033 and G-0034: blocking
(claims)"). The owner ruled that this note is written under the critic's
conditions (Ledger Ruling 2026-11-25 "Owner's decision on the blocking
results critique of G-0032, G-0033 and G-0034: report under the critic's
conditions").

## What was run
- Expensive detector: torchvision Faster R-CNN R50-FPN v2 (COCO person). It is
  called on a fixed stride of 12, and results are averaged over all 12 phases.
- Light detector: MobileNetV3-Large-FPN (COCO person).
- Both arms use the same detector caches. They make the same calls on the same
  frames in every one of the 540 (sequence, phase) rows (critic, finding 6).
- Candidate: carrier "lightb" of `sdb/track.py`. It takes D13's background-masked
  LK step, then the D10 light-detector snap on non-call frames. Configuration:
  configs/d15_attempt01.json (D10 keys of configs/d10_attempt01.json,
  bg_tol 1.0, fg_min 0.25; sha256
  b26d75ad587660f17fa4b6a21f8754da9733d024649b5f336dfff1cd237a9422).
- Comparison: the D10 carrier with the plain LK step (configs/d10_attempt01.json).
  It was run by the same script at the same commit (1ad5b88). Its val output
  equals the earlier D10 val run results/d10_val_gate.csv on every metric row.
- Selection:
  - The configuration was the first of up to 3 dev attempts. One attempt was run;
    it met the dev pin rule on the 45 SportsMOT train sequences (Ledger Ruling
    2026-11-24 "D15: configs/d15_attempt01.json pinned for G-0032, G-0033 and
    G-0034").
  - The configuration was fixed before any run: it is D14's configuration.
  - Goal 10 was chosen after both components' val results had been seen.
- Gate data: SportsMOT val, 45 sequences from 13 source videos. Dev data: the 45
  SportsMOT train sequences. No sequence and no source video is shared between
  them (critic, finding 5).
- Each arm was run twice. The CSVs and tracker files were byte-identical
  (A == B; Ledger Ruling 2026-11-25 "Results critique of G-0032, G-0033 and
  G-0034: blocking (claims)", Evidence).

## Gate results
- G-0032: lower bound of the 95% paired bootstrap CI (seed 20261124) of the
  per-sequence HOTA difference, lightb minus D10, both stride 12:
  −0.15643362483118833, bar > 0, **failed** (research/gates/G-0032.toml).
- G-0033: mean per-sequence MOTA difference: 0.23431565104007326, bar > 0,
  **passed** (research/gates/G-0033.toml).
- G-0034: mean per-sequence IDSW difference: −1.9425925925925924, bar ≤ 0,
  **passed** (research/gates/G-0034.toml).

G-0032's on_fail closes D15 negative (Ledger Direction-closed 2026-11-25).

## Reading of the val numbers
The figures below come from the critic's script,
research/diagnostics/G-0032_G-0034_critique.py, with its output in
research/diagnostics/G-0032_G-0034_critique_output.txt and
research/diagnostics/G-0032_G-0034_critique_mota_idsw_output.txt. All are
per-sequence 12-phase means over 45 sequences. The sequence-bootstrap CIs use
seed 20261124. The video-clustered CIs resample the 13 source videos.

- HOTA: no HOTA difference detected.
  - The mean difference is +0.043 on a D10 level of 30.656, with a median of
    +0.119; 26 sequences are higher and 19 lower.
  - 95% CI: [−0.156, +0.232] by sequence; [−0.248, +0.298] by video.
  - AssA: +0.110, CI [−0.338, +0.537]. DetA: −0.023, CI [−0.049, +0.0008].
    IDF1: −0.017, CI [−0.318, +0.263].
- MOTA: G-0033 passed, but the change is small and not robust.
  - The mean difference is +0.234 on a D10 level of −150.028, about 0.15% of
    the magnitude of that level.
  - The median sequence moves by +0.046; 23 sequences are higher and 22 lower.
  - 95% CI: [+0.0145, +0.4673] by sequence; [−0.194, +0.673] by video, which
    contains 0.
  - About 10% of the mean change (0.024) comes from the IDSW term of MOTA. The
    rest comes from false negatives and false positives.
- IDSW: G-0034 passed, but the effect is concentrated in a few sequences.
  - The mean difference is −1.94 switches per sequence on a D10 level of 63.174,
    with a median of −0.50; 29 sequences have fewer switches and 16 have more.
  - 95% CI: [−3.31, −0.70] by sequence; [−4.46, +0.35] by video, which
    contains 0.
  - Three sequences contribute −14.25, −13.08 and −12.25.
- Dev to val: the exploratory dev differences of the pinned attempt shrank
  on val:
  - HOTA from +0.255 to +0.043;
  - MOTA from +0.749 to +0.234;
  - IDSW from −5.85 to −1.94.

  (Dev numbers: research/designs/2026-11-24-masked-lk-light.iterations.md.)
- Counters, val:
  - The mask was taken on 33.7% of LK steps and dropped points on 21.2%.
  - The number of light-box snaps changed by 0.09% (4,470,211 against
    4,466,292).
  - These counters are consistent with the Design Note's named risk; they do
    not test it. No per-frame count of
    snaps changed by the mask was built (OC-119), so this note does not say how
    the snap and the mask interact.

## What this licenses
On SportsMOT val (third use), with this detector at a fixed stride of 12 and
the D10 light-detector carrier, the LK step that drops grid points moving like
the background, in configuration configs/d15_attempt01.json, showed no
detected HOTA difference from the plain LK step (95% CI [−0.156, +0.232];
G-0032 failed).
Its configuration was the first of up to 3 dev attempts, with 1 run, and the
Goal was chosen after the component val results.

The mean MOTA and mean IDSW gates passed. Both effects are small next to their
levels, and their video-clustered CIs contain 0. They are not a robust
improvement.

The result does not license claims about other configurations, strides,
detectors or datasets. It also does not say which stage causes any change, or
anything about net compute: the lightb arm's mean flow time per job was 64.0 ms
against 51.3 ms (research/diagnostics/G-0032_G-0034_critique_output.txt,
flow_ms_mean_avg), and timing was not a tested quantity.
