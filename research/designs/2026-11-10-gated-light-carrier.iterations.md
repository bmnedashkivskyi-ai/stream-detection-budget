# Iteration log — D10 (Goal 07, direction 1): ambiguity-gated light carrier at stride 12 on SportsMOT

Design Note: research/designs/2026-11-10-gated-light-carrier.md
Plan: docs/superpowers/plans/2026-11-10-d10-gated-light.md
Dev: all 45 SportsMOT train sequences. Base: results/d10_dev_base.csv (LK stride 8 and 12), reference results/d10_dev_d9ref.csv (D9 unchanged). N = 10. Pin rule (owner Ruling 2026-11-10 "Goal 07 D10: identity bar and robust pin rule"): `python -m sdb.gate_stats proxy-d10` prints pin_ok True.

## Caches train (Task 2)
- scripts/d10_caches.sh train (code @ 306b223), 2026-11-10: exit 0; 4 × 45 files; A == B
  for both detectors; wall 1 h 07 min 45 s. Mean ms per frame (frame 1 excluded): light
  an exploratory 12.05, R50 an exploratory 61.77. Checksums in data_manifest/README.md.
