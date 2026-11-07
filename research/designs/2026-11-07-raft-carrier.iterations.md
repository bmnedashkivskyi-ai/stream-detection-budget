# Iteration log — D8 (Goal 06, direction 1): RAFT-small dense-flow box carrier at stride 12

Design Note: research/designs/2026-11-07-raft-carrier.md
Plan: docs/superpowers/plans/2026-11-07-d8-raft-carrier.md
Dev: all 20 train1 sequences. Dev base: results/d8_dev_base.csv. Budget N = 10. Proxy: lower bound of the 95% paired bootstrap CI (seed 20261107) of per-sequence RAFT stride-12 mean − LK stride-8 mean > −1 (`python -m sdb.gate_stats proxy-d8`).

## Dev base (Task 2)
- scripts/d8_base.sh (code @ f6156d7): exit 0; 400 rows; CSV and tracker files
  A == B (sha256 4ade88ba93b1c67bcb1e579701ee67a60d2143d137577f54cbe165584b4b0a85);
  A 11:20, B 12:02.
- Means over the 20 sequences of per-sequence HOTA (exploratory dev): LK stride 8
  (8-phase mean) an exploratory 27.50, LK stride 12 (12-phase mean) an
  exploratory 26.15.
