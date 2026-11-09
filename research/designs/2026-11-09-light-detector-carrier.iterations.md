# Iteration log — D9 (Goal 06, direction 2): light-detector re-anchoring carrier at stride 12

Design Note: research/designs/2026-11-09-light-detector-carrier.md
Plan: docs/superpowers/plans/2026-11-09-d9-light-carrier.md
Dev: all 20 train1 sequences. Dev base: results/d8_dev_base.csv (LK stride 8 and 12, A == B). Budget N = 10. Proxy: lower bound of the 95% paired bootstrap CI (seed 20261107) of per-sequence light stride-12 mean − LK stride-8 mean > −1 (`python -m sdb.gate_stats proxy-d8`).

## Light cache train1 (Task 2)
- scripts/d9_light.sh train1 <20 dev sequences> (code @ 6cebd4a), 2026-11-09: exit 0;
  20 + 20 files; A == B (max_dbox 0.0, max_dscore 0.0 on every sequence); wall
  10 min 38 s for both passes. Mean ms per frame (frame 1 excluded): light an
  exploratory 11.67, R50 cache an exploratory 45.59. Checksums in data_manifest/README.md.
