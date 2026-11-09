# Iteration log — D9 (Goal 06, direction 2): light-detector re-anchoring carrier at stride 12

Design Note: research/designs/2026-11-09-light-detector-carrier.md
Plan: docs/superpowers/plans/2026-11-09-d9-light-carrier.md
Dev: all 20 train1 sequences. Dev base: results/d8_dev_base.csv (LK stride 8 and 12, A == B). Budget N = 10. Proxy: lower bound of the 95% paired bootstrap CI (seed 20261107) of per-sequence light stride-12 mean − LK stride-8 mean > −1 (`python -m sdb.gate_stats proxy-d8`).

## Light cache train1 (Task 2)
- scripts/d9_light.sh train1 <20 dev sequences> (code @ 6cebd4a), 2026-11-09: exit 0;
  20 + 20 files; A == B (max_dbox 0.0, max_dscore 0.0 on every sequence); wall
  10 min 38 s for both passes. Mean ms per frame (frame 1 excluded): light an
  exploratory 11.67, R50 cache an exploratory 45.59. Checksums in data_manifest/README.md.

## Attempt 01
- Change: none (as designed): light, mobilenet_v3_large_fpn, light_score 0.5,
  snap_iou 0.5, replace.
- Config: configs/d9_attempt01.json, sha256 482916c06c16fbc5d0e8455aedaf8a486c6acb342ed9b8d0fbb7edf557e492d1.
- Run: scripts/d9_attempt.sh 01 (2026-11-09).
- Outcome (exploratory dev): proxy MET. Code @ 13ccd70; exit 0; wall 55 min 60 s
  for A and B; 240 rows; CSV and tracker files A == B (sha256
  9fe050a4144b5ac1610da67790eb718736b2f0151b8e749cabe29aedc1205240).
  proxy_d8_mean_diff an exploratory +1.2255, proxy_d8_ci_lower an exploratory
  −0.0653 (bar > −1). Means over the 20 sequences: light stride 12 HOTA an
  exploratory 28.72 (DetA 52.19, AssA 17.00, IDSW 174.1) against LK stride 8
  27.50 (51.89, 15.74, 167.0) and LK stride 12 26.15 (49.09, 14.99, 158.9);
  above LK stride 8 on 13 of 20 sequences and above LK stride 12 on 15 of 20
  (exploratory). First attempt of D9 (best of 1).
