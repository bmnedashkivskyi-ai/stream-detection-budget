# Iteration log — D3 (Goal 02, direction 2): LK carrier + appearance-consistency budgeted trigger

Design Note: research/designs/2026-11-05-lk-appearance-trigger.md
Plan: docs/superpowers/plans/2026-11-05-d3-lk-appearance-trigger.md
Dev data: train1 dancetrack0006, 0008, 0012, 0032, 0051. Dev base: results/d1_dev_base.csv. Budget N = 10.

## Before attempt 1, code @ 5ab694e
- Determinism: duplicate smoke trigger run on dancetrack0032 (scratch
  config, τ = 0.5, not an attempt, its HOTA not used): CSV and tracker files
  A == B (scripts/ab_check.sh), CSV sha256
  78de18a23b9ca4a4c6eb1f445f7b3c22c547b34368db5a890423f907d7029943.
  Embedding stays on CUDA.
- τ calibration (sdb.calibrate_tau --tracker lk --trigger-config
  configs/d3_attempt01.json --q 20), run twice, identical: n = 47,102
  confidences, τ = 0.811842942237854 (20th percentile of app of reported
  tracks, frames ≥ 2, phase-0 stride 16, 5 dev sequences). A label-free
  statistic; no HOTA was looked at.

## Attempt 01
- Change: none (as designed): τ = 0.811842942237854, φ = 0.25, C_max = 4,
  min_gap = 0, budget 16, ResNet-18 ImageNet, CUDA.
- Config: configs/d3_attempt01.json, sha256 a6f6a2c2552a4d5c456dd1bac1983c28f4ce9bf4244c52f5bc96a44a44a0b2c7.
- Run: scripts/d3_attempt.sh 01.
- Outcome (exploratory dev): proxy NOT met. scripts/d3_attempt.sh exit 0,
  wall 2:19; CSV and tracker files A == B (sha256
  8617d66be38f4bcf1efda106cfc6d34e8d490a607d4b8ae9a16fb59d6948adfa);
  validity ok. proxy_every_margin = an exploratory −5.825903545075526
  (bar ≥ −5); proxy_rel_gain = an exploratory 0.02650885657854715
  (bar ≥ 0.05).
- Diagnosis (research/diagnostics/d3_attempt_diag.py →
  d3_attempt01_diag_dev.txt; exploratory dev, no HOTA):
  - Under phase-0 stride 16, Spearman of app with a track's IoU to its best
    GT box: an exploratory +0.546, +0.567, +0.295, +0.142, +0.535 on
    0006, 0008, 0012, 0032, 0051; of frames since the last call: an
    exploratory −0.225, −0.292, −0.216, −0.129, −0.240. On four of five
    sequences app tracks box error more closely than elapsed time (unlike
    D1's point survival).
  - Calls of attempt 01: 305 of 319 calls fired by the rule, 9 by full
    credit; median gap 16 on every sequence. The rule is satisfied almost
    whenever credit reaches 1, so the schedule is close to a stride 16 with
    small shifts: it rarely saves credit for later.
  - Reading: the next useful change makes the rule fire less readily (τ
    lower or φ higher), i.e. a threshold change. The owner's D1 closure
    Ruling says further tuning of τ, φ or min_gap needs practice 6 adopted
    first; this goes to the owner before attempt 02.

## Attempt 02
- Change: τ from the 20th to the 10th percentile of app (same label-free
  calibration, phase-0 stride 16, 5 dev sequences, run twice, identical:
  n = 47,102, τ = 0.7778434216976166). Everything else as attempt 01.
- Why: attempt 01's rule fired on 305 of 319 calls, almost whenever credit
  reached 1, so the schedule stayed close to stride 16. A lower τ counts
  only the sharper drops in appearance consistency, so the rule fires less
  readily and credit can build up for the frames where tracks look wrong.
  τ rather than φ (my call, decisions-log OC-023): a box sliding off one
  dancer lowers one track's app; φ = 0.5 would ignore such single-track
  failures, a lower τ keeps them. Allowed by owner Ruling 2026-11-05 "D3
  attempts may change τ, φ or min_gap one at a time within N = 10".
- Config: configs/d3_attempt02.json, sha256 76b067072cc42037f554ed3a3ba439c289243ecf8b40fa68043a93f1cb657e47.
- Run: scripts/d3_attempt.sh 02.
- Outcome (exploratory dev): proxy NOT met, worse than attempt 01.
  Exit 0, wall 2:19; A == B (sha256
  efdefb8c7717043c4d2a6536c60990c610ea3f5b34d5849d344ea6f3cb56a60f);
  validity ok. proxy_every_margin = an exploratory −6.997258832169862;
  proxy_rel_gain = an exploratory −0.021569861187996732.
- Diagnosis (d3_attempt02_diag_dev.txt, exploratory dev): with the lower τ
  the rule fired on 222 of 313 calls and full credit (C_max = 4) on 86;
  gaps up to 63 frames, 27 gaps of ≥ 32 frames (attempt 01: 22). Credit
  now builds up, but it is released mostly by the C_max cap after long
  gaps rather than by the rule, and HOTA fell.

## Attempt 03
- Change: C_max 4 → 2 (from attempt 02; τ stays at the 10th percentile).
- Why: attempt 02's loss came with more full-credit calls after gaps of up
  to 63 frames. C_max = 2 caps any gap at 32 frames while keeping one
  call of saved credit for the frames where app drops (my call, OC-024).
- Config: configs/d3_attempt03.json, sha256 6dc4cdb02dac8ac6ea67ab05b3e510933f1a1958c29e76244fbed4089959a70d.
- Run: scripts/d3_attempt.sh 03.
- Outcome (exploratory dev): proxy NOT met. Exit 0, wall 2:20; A == B
  (sha256 ffc1ac96bfe59600b54fabff15d90832e8f353391c3f87debb45c628bf1cdbba);
  validity ok. proxy_every_margin = an exploratory −6.7041398384894855;
  proxy_rel_gain = an exploratory −0.009538681985202706.
- Reading after 02 and 03 (exploratory dev): both changes that let credit
  build up (lower τ; lower τ with C_max 2) did worse than attempt 01,
  whose rule fired almost whenever credit allowed. Holding calls back
  costs more than the signal gains here.

## Attempt 04
- Change: from attempt 01 (τ at the 20th percentile, C_max 4), min_gap
  0 → 8: the rule may fire only when at least 8 frames have passed since
  the last call; full credit is unaffected.
- Why: attempt 01 is the best so far and its schedule is close to stride
  16 with small shifts; its diagnosis shows 14 gaps of ≤ 4 frames, i.e.
  calls spent on nearly the same frames. min_gap 8 removes those bursts
  without holding calls back otherwise. Same change as D1's attempt 3,
  which helped there (my call, OC-025).
- Config: configs/d3_attempt04.json, sha256 a31f7b9bcab7f95392a5c635bba03b58e0597ccffc0cdfb074aba092d67b8466.
- Run: scripts/d3_attempt.sh 04.
- Outcome (exploratory dev): proxy NOT met; best so far. Exit 0, wall 2:22;
  A == B (sha256 2975206893a10b844f05112ecd85fb73683c875677b98758d58a5b5905c78fc5);
  validity ok. proxy_every_margin = an exploratory −5.7406612255940175;
  proxy_rel_gain = an exploratory 0.03000765960208015.
- Diagnosis (d3_attempt04_diag_dev.txt, exploratory dev): no gaps ≤ 4
  left; 292 of 316 calls by the rule, 19 by full credit; still 21 gaps of
  ≥ 32 frames (up to 64), where app stayed high and credit built up to
  C_max = 4.

## Attempt 05
- Change: from attempt 04, C_max 4 → 2.
- Why: attempt 04's remaining long gaps (21 of ≥ 32 frames) are where
  credit runs to C_max = 4; attempts 02–03 showed long holds cost HOTA.
  C_max = 2 caps gaps at 32 frames (my call, OC-026).
- Config: configs/d3_attempt05.json, sha256 e53f60fc5fd62c0fd729030c7eb21d8a6cc5e4dc5898d0280b221cdb81ec9500.
- Run: scripts/d3_attempt.sh 05.
- Outcome of attempt 05 (exploratory dev): proxy NOT met, worse than 04.
  Exit 0, wall 2:19; A == B (sha256
  516b23ea3a2e67c57b485ef2ddc1250bdbb911655720553e0ce2a781285815cc);
  validity ok. proxy_every_margin = an exploratory −6.330345730137026;
  proxy_rel_gain = an exploratory 0.005803837604097168.
- Reading: capping gaps at 32 lost most of attempt 04's gain, so in 04 the
  long gaps fell where app stayed high and the saved credit was useful
  later.

## Attempt 06
- Change: from attempt 04, C_max 4 → 8.
- Why: attempt 05 (C_max 2) showed that limiting saved credit hurts when
  the rule decides where it is spent (with min_gap 8); letting more credit
  build up in stretches where app stays high tests the other side of the
  same lever (my call, OC-027).
- Config: configs/d3_attempt06.json, sha256 348724aac37bd2f4357edc04256dc6a118ef7c43871493ce51816c91a3adafbb.
- Run: scripts/d3_attempt.sh 06.
- Outcome of attempt 06 (exploratory dev): proxy NOT met, about equal to
  04. Exit 0, wall 2:21; A == B (sha256
  91b17c538c78fdf0df4587a88f103064203fd9a528511b86cc2267d1d019a570);
  validity ok. proxy_every_margin = an exploratory −5.728092448352481;
  proxy_rel_gain = an exploratory 0.030523549785292977.

## Attempt 07
- Change: from attempt 06, τ from the 20th to the 10th percentile
  (0.7778434216976166, the attempt-02 calibration).
- Why: with min_gap 8 and C_max 8 the rule still fires on most calls as
  soon as credit allows, and raising C_max alone changed little. A lower τ
  makes the rule wait in stretches where app stays high, so credit builds
  up and is spent when app drops sharply. Attempt 02 tried the same τ
  without min_gap and with C_max 4, where most extra calls came from the
  cap after long gaps; here min_gap stops bursts and C_max 8 lets the rule,
  not the cap, release the credit (my call, OC-028).
- Config: configs/d3_attempt07.json, sha256 b200f58733a37ebe14d42262e6614d170d489ea153ee194d0306cee04edc51b1.
- Run: scripts/d3_attempt.sh 07.
- Outcome of attempt 07 (exploratory dev): proxy NOT met, worst so far.
  Exit 0, wall 2:16; A == B (sha256
  9c7baeae94d542a59306aceebccb26ee87db734368655b9804f48d2d8077b359);
  validity ok. proxy_every_margin = an exploratory −7.559839912285497;
  proxy_rel_gain = an exploratory −0.04466121294923112.
- Reading after 7 of 10 attempts (exploratory dev): every change that lets
  the rule hold calls back (02, 03, 07) did worse than attempt 01; capping
  saved credit (05) also did worse; the best attempts (04, 06: an
  exploratory +0.030 relative to stride 16, an exploratory −5.73 against
  every frame) keep the schedule close to stride 16 and only remove
  bursts. Remaining moves are further threshold nudges in the same space.
  Asked the owner whether to run attempts 08–10 or close D3 now.
- Correction (claim audit of the outcome note, 2026-11-05): the attempt-01
  diagnosis above says app tracks box error more closely than elapsed time
  "on four of five sequences"; by absolute Spearman value it does on all
  five (dancetrack0032 only marginally: an exploratory 0.142 against an
  exploratory 0.129). The attempt-04 and attempt-06 entries do not measure
  how close their schedules are to stride 16.
