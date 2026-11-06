# Iteration log — D5 (Goal 04, direction 1): windowed appearance trigger at 1 in 12 against stride 8

Design Note: research/designs/2026-11-06-windowed-trigger-1in12.md
Plan: docs/superpowers/plans/2026-11-06-d5-trigger-1in12.md
Dev data: train1 dancetrack0006, 0008, 0012, 0032, 0051. Dev base: results/d5_dev_base.csv (every, stride8 phases 0..7, stride12 phases 0..11). Budget N = 10. Proxy: mean T − mean S8 ≥ 0 HOTA points (`python -m sdb.gate_stats proxy-s8`).

## Attempt 01
- Change: none (as designed): budget 12, W 96, A 8, B 2, min_gap 6, max_gap 16,
  τ 0.811842942237854, φ 0.25, ResNet-18 ImageNet on CUDA.
- Config: configs/d5_attempt01.json, sha256 de47cd859817abdbb022d3437365608162426cc43631d733fc8c1cae0570a759.
- Run: scripts/d5_attempt.sh 01, after the dev base (Task 2) is committed.
