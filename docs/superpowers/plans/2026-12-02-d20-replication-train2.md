# D20 D10 at Stride 12 vs LK at Stride 8 (DanceTrack train2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution mode:** subagent-driven-development for Task 1 (code). Tasks 2–4 are done by the Orchestrator (caches and the train2 run are long jobs; then the gate evaluation and the results text).

**Step 4 answers (research-cycle):** the plan evaluates gates (G-0047, G-0048); it runs long jobs (research-orchestrator:long-job); it has 4 tasks; it changes results text. Not lite mode. No parallel variants.

**Goal:** Gate modes G-0047 and G-0048, `scripts/d20_caches.sh` and `scripts/d20_train2.sh`; build the train2 caches; run D10 (configs/d10_attempt01.json) at stride 12 and LK at stride 8 on DanceTrack train2 once, A and B; evaluate both gates once.

**Architecture:**
- `sdb/gate_stats.py` (OC-155): `D20_SEQS` (the 20 names in research/gates/G-0047.toml, sorted), `SEED_D20 = 20261202`, modes `G-0047 CAND BASE` and `G-0048 CAND BASE`: reuse `_d10_diffs(cand, base, col)` (12 stride12 rows vs 8 stride8 rows per sequence) and `_ci_lower(d, SEED_D20)`; the value is the sentinel (−1e9 for G-0047, +1e9 for G-0048) unless the sorted sequence list equals `D20_SEQS`. Add both modes wherever the module lists accepted modes (argparse choices, docstring/help). Value printed last at full precision, as the other modes.
- `scripts/d20_caches.sh` (OC-154): refuses unless research/LEDGER.md has `Gate-committed · G-0047` and `Gate-committed · G-0048` headings; data `data/dancetrack/train2`, sequences = sorted listing (must be 20); builds `runs/dets/train2` (sdb.detect default model) and `runs/dets_light/train2` (`--model mobilenet_v3_large_fpn`), each twice (A, then B in `<dir>_check`), as scripts/d10_caches.sh does; compares A with B by `sdb.compare_dets` exactly as d10_caches.sh (non-zero exit on mismatch); finally prints `sha256sum` output for every A file (`<sha256>  runs/dets/train2/<seq>.npz`, `<sha256>  runs/dets_light/train2/<seq>.npz`). `LIMIT=N` with `OUT_ROOT=runs/scratch` allowed for smoke runs only; `DETERMINISTIC=1` as d10_caches.sh.
- `scripts/d20_train2.sh` (OC-156): scripts/d19_val.sh with: guard on `Gate-committed · G-0047` / `· G-0048`; data `data/dancetrack/train2`, 20 sequences; manifest check of `runs/dets/train2` and `runs/dets_light/train2`; arms lk8_A, lk8_B (`--tracker lk --dets runs/dets/train2 --schedules stride8` → `results/d20_train2_lk8.csv`, 160 rows; B in `runs/d20_train2/check/`), d10_A, d10_B (`--tracker light --dets runs/dets/train2 --light-dets runs/dets_light/train2 --carrier-config configs/d10_attempt01.json --schedules stride12` → `results/d20_train2_d10.csv`, 240 rows); same meta check, `scripts/ab_check.sh` per arm, `D20_RESUME=1`.

**Tech Stack:** as D19.

**Spec:** research/designs/2026-12-02-d20-replication-train2.md (OC-153..OC-157). Gates: research/gates/G-0047.toml, G-0048.toml.

## Global Constraints

- Gate data: DanceTrack train2 (`data/dancetrack/train2`, 20 sequences). Implementers never run a tracker or metric on it; the only detector run allowed to an implementer is the cache smoke run (`LIMIT=2 OUT_ROOT=runs/scratch`, two sequences), which produces no metric.
- Every run: ≤ 4 workers, `taskset -c 0-6,8-11`, A and B identical (caches within compare_dets tolerances; CSV and tracker files byte-identical), one pass at a time.
- Gates: G-0047 > −1 and G-0048 ≤ 0 on `results/d20_train2_d10.csv` (CAND) and `results/d20_train2_lk8.csv` (BASE); sentinels −1e9 / +1e9.
- Manifest lines in one format only: `<sha256>  <path>` (two spaces).
- Commit messages carry no co-author trailer.

## Review Focus

- G-0047/G-0048 on hand-built files equal direct numpy computations (bootstrap reproduced with seed 20261202 and n = 20); sentinels on 19 or 21 sequences, a different sequence set, wrong phase counts in either file (a stride8 file passed as CAND and vice versa).
- Existing modes unchanged (full gate_stats test suite passes).
- Static tests of both scripts: the guard literals, the manifest check before any run, the pass order, the row counts 160 and 240, no override variable other than `D20_RESUME` (run script) and `LIMIT`/`OUT_ROOT`/`DETERMINISTIC`/`SEQS` for smoke (cache script).

---

### Task 1: gate modes and scripts

**Files:** modify `sdb/gate_stats.py`; create `scripts/d20_caches.sh`, `scripts/d20_train2.sh`; tests in `tests/test_gate_stats.py`, new `tests/test_d20_scripts.py`.

- [ ] Failing tests first (RED shown): Review Focus lines 1 and 3.
- [ ] Implement.
- [ ] Cache smoke: `LIMIT=2 OUT_ROOT=runs/scratch SEQS="dancetrack0057 dancetrack0069" scripts/d20_caches.sh` (0069 is the longest sequence): exit 0, A == B, sha256 lines printed. Nothing else on train2.
- [ ] Full suite PASS; commit. Report the exact Task 2 and Task 3 commands.

### Task 2: caches (Orchestrator, long job)
- [ ] `scripts/d20_caches.sh`. Done = exit 0, 20 + 20 files in each of A and B, compare_dets MATCH for all; append the 40 sha256 lines to data_manifest/README.md; commit.

### Task 3: train2 run (Orchestrator, long job)
- [ ] `scripts/d20_train2.sh`. Done = exit 0, 160 + 240 rows, A == B for both arms, metas checked. Commit the CSVs, metas and timing files.

### Task 4: gates and results (Orchestrator)
- [ ] `gate_check.py check`; evaluate G-0047 and G-0048 once each with a blind recompute; `Gate-evaluated` entries.
- [ ] Reported metrics (OC-157): calls, MOTA, DetA, AssA differences with bootstrap CIs; results-critique, outcome note, claim audit, `Direction-closed`, Goal 14 `Concept-review`.
