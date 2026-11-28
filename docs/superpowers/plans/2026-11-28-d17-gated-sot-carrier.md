# D17 Single-Object Tracker per Track with an Ambiguity Fallback to LK (dev SportsMOT, gates MOT17) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution mode:** subagent-driven-development for Tasks 1 and 2 (code). Tasks 3 and 4 are done by the Orchestrator (dev attempts and the MOT17 gate run are long jobs; then the gate evaluation and the results text).

**Step 4 answers (research-cycle):** the plan evaluates gates (G-0038, G-0039, G-0040); it runs long jobs (research-orchestrator:long-job); it has 4 tasks; it changes results text. So it is not lite mode. No parallel variants (attempts run one at a time).

**Goal:** Add carrier "sotg" (carrier "sot" with an ambiguity fallback to the LK step), run up to 3 dev attempts on the 45 SportsMOT train sequences under the D16 pin rule against results/d15_dev_d10.csv, and, if one is pinned, evaluate G-0038, G-0039 and G-0040 once on MOT17 train (prepared for D16, data_manifest/README.md).

**Architecture:**
- `sdb/track.py` `run_sequence(carrier="sotg")`: exactly the "sot" step (OC-120, OC-129, OC-131, OC-132) on frame t ≥ 2, then one ambiguity pass over all tracks (misses included): a track whose box after its update has IoU ≥ `amb_iou` with any other track's box after update is ambiguous; its box becomes `flow_box(prev_grey, cur_grey, box_before_update)` (box and conf from LK), and its tracker is re-initialised on that box with `sot_init` (OC-132 failure handling applies). Both tracks of a pair are ambiguous. Grey frames at FLOW_SCALE (as "lk") and BGR frames, each loaded once per frame. Calls, matching, births, removal unchanged. `parse_sotg_config(path) -> (dict, sha256)`: keys exactly `carrier` ("sotg"), `model`, `min_score` (checks of `parse_sot_config`), `amb_iou` (float, not bool, 0 < x < 1). Timing: the "sot" counters plus `sotg_ambiguous`. All other carriers unchanged.
- `sdb/run_schedules.py`: `--tracker sotg` needs `--carrier-config`, no `--light-dets`; meta `tracker` "sotg", `carrier_config_sha256`, `sot_model_sha256`; timing keys summed.
- `sdb/gate_stats.py`: modes `G-0038`, `G-0039`, `G-0040` (`CAND BASE`; as G-0035..G-0037: the 7 MOT17 sequences, 12-phase means, mean difference, sentinels). The dev pin check uses the existing `proxy-d16 BASE CAND` (same rule and seed, OC-138).
- Scripts (copies of the D16 ones): `scripts/d17_attempt.sh NN` (`--tracker sotg --carrier-config configs/d17_attemptNN.json` → `results/d17_dev_attemptNN.csv`, B in `runs/d17_dev/check/`, then `gate_stats proxy-d16 results/d15_dev_d10.csv results/d17_dev_attemptNN.csv`), `scripts/d17_pin_guard.sh` (`pin_guard17`, heading `pinned for G-0038`), `scripts/d17_mot17.sh NN` (arms d10_A, d10_B, sotg_A, sotg_B → `results/d17_mot17_d10.csv`, `results/d17_mot17_sotg.csv`; MOT17 caches checked against data_manifest/README.md; guard literals `research/LEDGER.md`, `configs/d17_attemptNN.json`, `results/d17_dev_attemptNN.csv`). `D17_RESUME=1` resumes.
- Config `configs/d17_attempt01.json`: `{"carrier": "sotg", "model": "nano", "min_score": 0.0, "amb_iou": 0.3}`.

**Tech Stack:** as D16.

**Spec:** research/designs/2026-11-28-gated-sot-carrier.md (with research/decisions-log.md OC-135..OC-140). Gates: research/gates/G-0038.toml, G-0039.toml, G-0040.toml.

## Global Constraints

- Dev: `data/sportsmot/train` (45 sequences), cache `runs/dets/sportsmot_train`; dev base `results/d15_dev_d10.csv`.
- Gate data: MOT17 train (`data/mot17/train`, the 7 sequences, caches `runs/dets/mot17_train`, `runs/dets_light/mot17_train`, sha256 in data_manifest/README.md). No D17 run on MOT17 before the pin Ruling naming G-0038.
- Every run: stride12 only, 12 phases, `--workers 4`, `taskset -c 0-6,8-11`, A and B with CSV and tracker files A == B (`scripts/ab_check.sh`), one run at a time.
- Pin rule (`proxy-d16`): hota_ci_lower > 0 (seed 20261125), mota_mean > 0, idsw_mean ≤ 0; pin_ok last.
- Gates: G-0038 > 0, G-0039 > 0, G-0040 ≤ 0 on `results/d17_mot17_sotg.csv` (CAND) and `results/d17_mot17_d10.csv` (BASE); sentinels −1e9 / −1e9 / +1e9.
- Pin guard `pin_guard17 LEDGER CONFIG ATTEMPT_CSV`: as `pin_guard16` with heading `^## .* · Ruling · .*pinned for G-0038`.
- Determinism: the Task 1 smoke runs one train sequence, phase 0, twice with attempt 01 and requires identical tracker files (as OC-127).

## Review Focus

- "sot", "lk", "light", "lkb", "lightb" outputs unchanged: existing golden tests pass, plus one train sequence's `--tracker sot` (configs/d16_attempt03.json) tracker file byte-identical to HEAD before the change (smoke).
- "sotg" with amb_iou above 1 (dict passed directly) equals "sot" byte for byte on a synthetic sequence and on one real train sequence, phase 0 (tests; real one in the smoke).
- Fake-tracker test: two tracks whose updated boxes overlap at IoU ≥ amb_iou both take the LK box, are re-initialised on it, and are counted in sotg_ambiguous; a third, non-overlapping track keeps its tracker box.
- `parse_sotg_config`: missing or unknown key, carrier other than "sotg", amb_iou 0, 1.0 or a bool, the "sot" checks → error; attempt 01 valid.
- G-0038..G-0040 on hand-built files equal direct numpy means; sentinel cases as G-0035..G-0037; pin guard fixture cases as pin_guard16 with the G-0038 heading; static test: `d17_mot17.sh` passes the three literals and has no override.

---

### Task 1: carrier "sotg", config, run_schedules

**Files:** modify `sdb/track.py`, `sdb/run_schedules.py`; create `configs/d17_attempt01.json`; tests in `tests/test_track.py`, `tests/test_run_schedules.py`.

- [ ] Failing tests first (RED shown): Review Focus lines 1–4.
- [ ] Implement.
- [ ] Smoke (train only, scratch runs dir): before and after the change `--tracker sot` (configs/d16_attempt03.json) on the first sorted train sequence, phase 0: byte-identical; "sotg" with amb_iou 1.5 (dict) equals "sot" there; `--tracker sotg` attempt 01 on the same sequence twice: identical tracker files; on the largest train sequence: exit 0; report the counters (sotg_ambiguous share) and ms/frame, no metric values.
- [ ] Full suite PASS; commit.

### Task 2: gate modes, scripts

**Files:** modify `sdb/gate_stats.py`; create `scripts/d17_attempt.sh`, `scripts/d17_pin_guard.sh`, `scripts/d17_mot17.sh`; tests in `tests/test_gate_stats.py`, new `tests/test_d17_scripts.py`.

- [ ] Failing tests first (RED shown): Review Focus line 5.
- [ ] Implement (copies of the D16 scripts and gate modes).
- [ ] Full suite PASS; commit. Report the exact Task 3 and 4 commands.

### Task 3: dev attempts (Orchestrator, long jobs)
- [ ] `scripts/d17_attempt.sh 01`; log in `research/designs/2026-11-28-gated-sot-carrier.iterations.md` (proxy values, pin_ok, sotg_ambiguous share, wall time, HOTA, DetA, AssA, MOTA, IDSW against the base and against D16 attempt 03; exploratory). Commit CSV and metas.
- [ ] pin_ok True: pin Ruling "D17: configs/d17_attemptNN.json pinned for G-0038, G-0039 and G-0040", quoting the config sha256 and the attempt meta's git_commit. Else attempt 02, then 03 (one of amb_iou, model changed against the attempt before; OC before the run, OC-140). After 3 without pin_ok: `Direction-closed` negative, Goal 11 `Concept-review` (K = 2), stop.
- [ ] Past 2026-12-05 with runs unfinished: stop, ask the owner (OC-139).

### Task 4: MOT17 gates (Orchestrator)
- [ ] After the pin Ruling: `scripts/d17_mot17.sh NN` (long job). Done = exit 0, 84 + 84 rows, A == B, metas checked. Commit.
- [ ] `gate_check.py check`; evaluate G-0038..G-0040 once each with a blind recompute; `Gate-evaluated` entries.
- [ ] Results-critique, outcome note, claim audit, `Direction-closed`, Goal 11 `Concept-review` (K = 2).
