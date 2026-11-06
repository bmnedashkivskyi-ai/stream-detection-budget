# Iteration log — D5 (Goal 04, direction 1): windowed appearance trigger at 1 in 12 against stride 8

Design Note: research/designs/2026-11-06-windowed-trigger-1in12.md
Plan: docs/superpowers/plans/2026-11-06-d5-trigger-1in12.md
Dev data: train1 dancetrack0006, 0008, 0012, 0032, 0051. Dev base: results/d5_dev_base.csv (every, stride8 phases 0..7, stride12 phases 0..11). Budget N = 10. Proxy: mean T − mean S8 ≥ 0 HOTA points (`python -m sdb.gate_stats proxy-s8`).

## Attempt 01
- Change: none (as designed): budget 12, W 96, A 8, B 2, min_gap 6, max_gap 16,
  τ 0.811842942237854, φ 0.25, ResNet-18 ImageNet on CUDA.
- Config: configs/d5_attempt01.json, sha256 de47cd859817abdbb022d3437365608162426cc43631d733fc8c1cae0570a759.
- Run: scripts/d5_attempt.sh 01, after the dev base (Task 2) is committed.

## Dev base (Task 2)
- scripts/d5_base.sh: exit 0; 105 rows; CSV and tracker files A == B (sha256
  cf47ffd62e3b77448deb9628c3ccc8f8b3732c08f1df18a4a4716c254f0a28e1); A 08:18, B 08:28.
- Code: started at 7cabf37; meta records HEAD ee8d398 (this log's commit, made
  during the run; no code change between them) and git_dirty true (the run's own
  untracked output files in results/ at meta write time).
- Means over the 5 sequences of per-sequence HOTA (exploratory dev): every an
  exploratory 30.835, stride8 (8-phase mean) an exploratory 26.340, stride12
  (12-phase mean) an exploratory 25.496. So the proxy asks the trigger at 1 in
  12 for an exploratory +0.84 over the equal-call stride 12.
- Outcome (exploratory dev): proxy NOT met. Code @ 76f343e; exit 0, A 08:30:57,
  B 08:32:07; CSV and tracker files A == B (sha256
  0821a7615e7cf5ed17507a1c1f0626274292b9f0230c625261bbe4e8126535b2); validity ok
  (budget 12). proxy_s8_diff = an exploratory −1.6618042428441626 (bar ≥ 0).
  Per-sequence (exploratory): trigger below the 12-phase stride 12 on 4 of 5
  sequences (above only on dancetrack0012), i.e. below the equal-call stride.
- Diagnosis (research/diagnostics/d4_attempt_diag.py → d5_attempt01_diag_dev.txt;
  exploratory dev, no HOTA): of the trigger calls after frame 1, 320 fired by the
  rule, 91 by the max gap, 12 by catch-up; median gap 11–12, max 25 on every
  sequence, 19 gaps of ≥ 24 frames (stride 12 never waits more than 12). The
  rule spends the window's allowance early at min_gap 6 (up to B = 2 ahead of
  pace); when a window's allowance is gone, max_gap cannot fire and the wait
  runs to the next window.

## Attempt 02
- Change (from 01): min_gap 6 → 9 (my call, OC-047).
- Reason: attempt 01's long waits came from calls spent at the minimum spacing
  early in a window; a larger minimum spacing caps how fast the rule can borrow,
  so fewer windows run dry before their end.
- Config: configs/d5_attempt02.json, sha256 6b00bed32e10131b3c008771ea6b8320150eb63e0a8b9dca925d4adc13e774a2.
- Run: scripts/d5_attempt.sh 02.
- Outcome (exploratory dev): proxy NOT met. Code @ 11c870a; exit 0, A 08:38:15,
  B 08:39:25; A == B; validity ok. proxy_s8_diff = an exploratory
  −1.2949664002002557 (bar ≥ 0). Per sequence (exploratory): above stride 8 on
  dancetrack0006 and 0008, below on 0012, 0032 (by about 4 points) and 0051;
  mean still below the 12-phase stride 12.
- Diagnosis (d5_attempt02_diag_dev.txt; exploratory dev, no HOTA): gaps ≥ 24
  fell from 19 to 8 and median gap is 10–11; on dancetrack0032 and 0051 the
  rule fired 49 of 50 and 83 of 100 trigger calls, i.e. at almost every frame
  min_gap allowed, so those windows still ran dry before their end.

## Attempt 03
- Change (from 02, named base per OC-045): φ 0.25 → 0.5 (my call, OC-048).
- Reason: the rule fires at nearly every allowed frame on 0032 and 0051; asking
  for half the reported tracks below τ instead of a quarter keeps calls for
  frames where many boxes drift together and leaves the rest to max gap and
  catch-up spacing.
- Config: configs/d5_attempt03.json, sha256 db5b6bb4c0796612c9bdeeb8b9a78127836f0cf9de856d180a19d15d3693eb60.
- Run: scripts/d5_attempt.sh 03.
- Outcome (exploratory dev): proxy NOT met. Code @ 87f73ac; exit 0, A 08:45:31,
  B 08:46:41; A == B; validity ok. proxy_s8_diff = an exploratory
  −1.2272273517318837 (bar ≥ 0). dancetrack0032 an exploratory 23.55 against an
  exploratory 27.23 for stride 8, as in attempts 01 and 02.
- Diagnosis (d5_attempt03_diag_dev.txt; exploratory dev, no HOTA): the rule now
  fires 17–54 of the calls per sequence, the rest come from max gap and spaced
  catch-up; gaps ≥ 24 only on dancetrack0032 (3). Fixed strides vary by phase
  alone with a standard deviation of an exploratory 0.66–2.87 HOTA per sequence
  (largest on dancetrack0032 at stride 12), while a trigger run is one schedule,
  not a phase mean.

## Reading after 3 of 10 (exploratory dev)
Three attempts gave an exploratory −1.66, −1.29 and −1.23 against stride 8;
their spread is within what a single fixed-stride phase varies by on these
sequences, and all three sit below the equal-call 12-phase stride 12 mean. Each
change moved where calls come from (rule vs max gap vs catch-up) without
moving the mean beyond that spread.

## Correction (2026-11-06, after the outcome note's claim audit)
The reading above compares the spread of three 5-sequence mean proxy values
with the per-sequence phase standard deviation of a fixed stride; these are
different quantities, and no noise estimate for a 5-sequence mean was
computed. "Within what a single fixed-stride phase varies by" is withdrawn;
the three values differ by an exploratory 0.43 and whether that is beyond
noise is not shown. The same comparison was in the question put to the owner
before the closing Ruling.
