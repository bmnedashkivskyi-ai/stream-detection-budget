# Iteration log — D4 (Goal 03, direction 1): appearance trigger under a 128-frame windowed budget

Design Note: research/designs/2026-11-05-windowed-appearance-trigger.md
Plan: docs/superpowers/plans/2026-11-05-d4-windowed-trigger.md
Dev data: train1 dancetrack0006, 0008, 0012, 0032, 0051. Dev base: results/d1_dev_base.csv. Budget N = 10.

## Before attempt 1
- Determinism: duplicate run of the attempt-1 config on dancetrack0032
  (code @ 44ec12a, not an attempt, its HOTA not used): CSV and tracker
  files A == B, CSV sha256
  040ddc00ed33a058d73d35b260a672b305704dfd5bcc9531e341ddd742e11e0a.
- τ carried over from D3 attempt 01 (0.811842942237854), as designed.

## Attempt 01
- Change: none (as designed): W 128, A 8, B 2, min_gap 8, max_gap 32,
  τ 0.811842942237854, φ 0.25, ResNet-18 ImageNet on CUDA.
- Config: configs/d4_attempt01.json, sha256 2f6e5b06d2d3ed70319ef567859b39b6298e301bda2677eb740a763e91c4a6b0.
- Run: scripts/d4_attempt.sh 01 (after the final-review fix wave).
- Outcome (exploratory dev): proxy NOT met, close on both bars. Code @
  87ab86e; exit 0, wall 2:23; CSV and tracker files A == B (sha256
  b3eaae21af8d2cc8106d4ab9df785ee726b889fa898b3798a7ff829660d3431f);
  validity ok. proxy_every_margin = an exploratory −5.332769758297069
  (bar ≥ −5); proxy_rel_gain = an exploratory 0.04674971809758433 (bar ≥ 0.05).
- Diagnosis (research/diagnostics/d4_attempt_diag.py →
  d4_attempt01_diag_dev.txt; exploratory dev, no HOTA): of 317 trigger
  calls, 278 fired by the rule, 24 by the max gap, 15 by catch-up; median
  gap 12–16; 60 gaps of ≥ 24 frames. The rule fires as soon as min_gap and
  the pace bound allow, so the borrowed calls go to ordinary frames and the
  window then waits up to the max gap.

## Attempt 02
- Change: from attempt 01, τ from the 20th to the 10th percentile of app
  (0.7778434216976166, D3 attempt-02 calibration).
- Why: with the max gap and catch-up already spending the allowance, a
  stricter rule should keep the borrowed calls for sharp appearance drops
  instead of spending them on ordinary frames (my call, OC-035). D3's
  attempt 02 lost with the same τ because there nothing but the C_max cap
  spent held-back credit; here max gap and catch-up do.
- Config: configs/d4_attempt02.json, sha256 f6791fab54f54bce2e9b52a5bbaf5236a3b125f91753e4e5880e96b6b4436e49.
- Run: scripts/d4_attempt.sh 02.
- Outcome of attempt 02 (exploratory dev): proxy NOT met, worse than 01.
  Exit 0, wall 2:22; A == B (sha256
  f3600bbdf0a4ef65beae2192deefc815d5a2ed105004d8a62db8c91a8a6322cb);
  validity ok. proxy_every_margin = an exploratory −6.281781811359085;
  proxy_rel_gain = an exploratory 0.00779716189288225.

## Attempt 03
- Change: from attempt 01, B 2 → 4 (the rule may run up to 4 calls ahead
  of stride pace within a window).
- Why: attempt 02 (fewer rule calls, more max-gap and catch-up calls) did
  worse than 01, so the rule's choices are worth more than the fallback's;
  a larger B lets the rule place more of each window's calls (my call,
  OC-036).
- Config: configs/d4_attempt03.json, sha256 7f0e4b33dbb8de3111ad543338e144a6c0b1cafa34df89b973dceaed441dfbef.
- Run: scripts/d4_attempt.sh 03.
- Outcome of attempt 03 (exploratory dev): proxy NOT met, worse than 01.
  Exit 0, wall 2:26; A == B (sha256
  02a56d80b01853624479379d62f1c194cc59d132e85445478f84238de3af7d16);
  validity ok. proxy_every_margin = an exploratory −5.9963405410948205;
  proxy_rel_gain = an exploratory 0.01951320605400287.

## Attempt 04
- Change: from attempt 01, B 2 → 1.
- Why: B = 4 did worse than B = 2, so more borrowing room front-loads
  windows and lengthens later waits; B = 1 tests the other side (my call,
  OC-037).
- Config: configs/d4_attempt04.json, sha256 b0af4d3a447e9f7b7c228345f7d311e0ef37231541cfa55074eb9f8d42db5862.
- Run: scripts/d4_attempt.sh 04.
- Outcome of attempt 04 (exploratory dev): proxy NOT met, worse than 01.
  Exit 0, wall 2:28; A == B (sha256
  46e19f61fbf861022e792f7af210a8691e0473195f599cee6696e8ddffa6eab3);
  validity ok. proxy_every_margin = an exploratory −6.611054707499399;
  proxy_rel_gain = an exploratory −0.005717967817227374.
- Reading: B = 1, 2, 4 gave an exploratory −0.0057, +0.0467, +0.0195
  relative to stride 16; B = 2 is kept.

## Attempt 05
- Change: from attempt 01, max_gap 32 → 24.
- Why: attempt 01 had 60 gaps of ≥ 24 frames, mostly windows waiting after
  the rule spent its borrowed calls; a 24-frame max gap shortens those
  waits while the rule keeps the same room (my call, OC-038).
- Config: configs/d4_attempt05.json, sha256 eb5ead10300b899a72f1f87b0cf48258f5d5cb9a2a522688c1208510f4ba37a1.
- Run: scripts/d4_attempt.sh 05.
- Outcome of attempt 05 (exploratory dev): proxy NOT met, a little worse
  than 01. Exit 0, wall 2:23; A == B (sha256
  98c470932146099de4d47711b9d8973fc3d36cb7217e18477f699120df1d93db);
  validity ok. proxy_every_margin = an exploratory −5.579524799841359;
  proxy_rel_gain = an exploratory 0.036621564726365304.

## Attempt 06
- Change: from attempt 01, W 128 → 256 with A 8 → 16 (A = W/16 as the
  parser requires; one change, the window length).
- Why: with B and max_gap tried both ways around attempt 01's values, the
  remaining lever on the budget scheme itself is the window length; a
  longer window lets the same pace bound and catch-up place calls over a
  longer stretch (my call, OC-039).
- Config: configs/d4_attempt06.json, sha256 88f74e66f97b9bbefd978a75b1199f7c0c826b44c3d1a87187011a2e4464ea38.
- Run: scripts/d4_attempt.sh 06.
- Outcome of attempt 06 (exploratory dev): proxy NOT met, worse than 01.
  Exit 0, wall 2:23; A == B (sha256
  d9dc996431ba89bdcd1fde34562fb42a8d68e995108e7bb167e12f8fe425c072);
  validity ok. proxy_every_margin = an exploratory −6.09858155880708;
  proxy_rel_gain = an exploratory 0.015316685076199784.
- Reading after 6 of 10 attempts (exploratory dev): every single change
  around attempt 01 (τ lower, B 1 or 4, max_gap 24, W 256) scored lower
  than attempt 01 on both proxy numbers; relative gains over stride 16 span
  an exploratory −0.006 to +0.047. Asked the owner whether to run attempts
  07–10 or close D4 now.
