# D18 Sparse Light Carrier (dev SportsMOT, gates MOT17) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution mode:** subagent-driven-development for Tasks 1 and 2 (code). Tasks 3 and 4 are done by the Orchestrator (dev attempts and the MOT17 gate run are long jobs; then the gate evaluation and the results text).

**Step 4 answers (research-cycle):** the plan evaluates gates (G-0041, G-0042, G-0044); it runs long jobs (research-orchestrator:long-job); it has 4 tasks; it changes results text. So it is not lite mode. No parallel variants (attempts run one at a time).

**Goal:** Add carrier "lights" (the D10 light carrier with the light snap only on non-call frames whose frames-since-call is in `light_at`), run up to 3 dev attempts on the 45 SportsMOT train sequences under the pin rule OC-144 against LK stride 8 (results/d10_dev_base.csv, stride8), and, if one is pinned, evaluate G-0041, G-0042 and G-0044 once on MOT17 train.

**Architecture:**
- `sdb/track.py` `run_sequence(carrier="lights")`: exactly "light" (LK step, then `snap_boxes` with D10's veto on non-call frames t ≥ 2) except that the snap runs only when `since` ∈ `carrier_cfg["light_at"]`; on the other non-call frames only the LK step. With `timing` a dict, `timing["light_frames"]` counts the non-call frames t ≥ 2 with `since` ∈ `light_at` (OC-142), whether or not a snap pair follows; the "light" carrier counts every non-call frame t ≥ 2 into the same key. `parse_lights_config(path) -> (dict, sha256)`: keys exactly those of `parse_light_config`'s required keys plus `amb_iou` and `light_at` (no D11 keys), carrier "lights", the "light" checks, `light_at` a non-empty strictly increasing list of ints (not bools) in 1..11.
- `sdb/run_schedules.py`: `--tracker lights` needs `--light-dets` and `--carrier-config`; meta `tracker` "lights", `carrier_config_sha256`, `light_dets_sha256`; timing key `light_frames` per job.
- `sdb/gate_stats.py`: mode `proxy-d18 BASE CAND` (dev, OC-144): BASE = results/d10_dev_base.csv rows stride8 (8 phases), CAND = stride12 (12 phases), CAND's timing file beside it, detector time from the SportsMOT train caches (`runs/dets/sportsmot_train`, `runs/dets_light/sportsmot_train`, per-sequence mean of `ms_per_frame`, frame 1 excluded, OC-143); prints hota_ci_lower (paired bootstrap 95%, 10,000 draws, seed 20261125), idsw_mean, time_cand, time_base, time_diff, pin_ok last (hota_ci_lower > −1 and idsw_mean ≤ 0 and time_diff < 0). Gate modes `G-0041 CAND BASE`, `G-0042 CAND BASE`, `G-0044 CAND BASE` exactly as the metric texts of research/gates/G-0041.toml, G-0042.toml, G-0044.toml (G-0044 reads CAND's `.timing.json` and `results/d18_mot17_cache_ms.csv`); value printed last at full precision.
- Scripts: `scripts/d18_attempt.sh NN` (`--tracker lights --light-dets runs/dets_light/sportsmot_train --carrier-config configs/d18_attemptNN.json --schedules stride12` → `results/d18_dev_attemptNN.csv`, B in `runs/d18_dev/check/`, `scripts/ab_check.sh`, then `gate_stats proxy-d18 results/d10_dev_base.csv results/d18_dev_attemptNN.csv`); `scripts/d18_pin_guard.sh` (`pin_guard18`, heading `^## .* · Ruling · .*pinned for G-0041`, otherwise as `pin_guard17`); `scripts/d18_mot17.sh NN` (pin guard; MOT17 caches sha256 = data_manifest/README.md; writes `results/d18_mot17_cache_ms.csv` (seq, expensive_ms, light_ms) only after both checks; arms lk8_A, lk8_B (`--tracker lk --schedules stride8` → `results/d18_mot17_lk8.csv`), lights_A, lights_B (→ `results/d18_mot17_lights.csv`); A == B each; `D18_RESUME=1` resumes).
- Config `configs/d18_attempt01.json`: configs/d10_attempt01.json with `"carrier": "lights"` and `"light_at": [6]`.

**Tech Stack:** as D10/D15 (Python, numpy, OpenCV LK, TrackEval).

**Spec:** research/designs/2026-11-30-sparse-light-carrier.md (with research/decisions-log.md OC-141..OC-146). Gates: research/gates/G-0041.toml, G-0042.toml, G-0044.toml (G-0043 withdrawn, Ledger Override 2026-11-30).

## Global Constraints

- Dev: `data/sportsmot/train` (45 sequences), caches `runs/dets/sportsmot_train`, `runs/dets_light/sportsmot_train`; dev base `results/d10_dev_base.csv` (stride8 rows).
- Gate data: MOT17 train (`data/mot17/train`, 7 sequences, caches `runs/dets/mot17_train`, `runs/dets_light/mot17_train`, sha256 in data_manifest/README.md). No D18 run on MOT17, and no read of the MOT17 caches' `ms_per_frame`, before the pin Ruling naming G-0041.
- Every run: `--workers 4`, `taskset -c 0-6,8-11`, A and B with CSV and tracker files A == B (`scripts/ab_check.sh`), one run at a time. Dev attempts: stride12 only, 12 phases.
- Pin rule (`proxy-d18`, OC-144): hota_ci_lower > −1 (seed 20261125), idsw_mean ≤ 0, time_diff < 0; pin_ok last.
- Gates: G-0041 > −1, G-0042 ≤ 0, G-0044 < 0 on `results/d18_mot17_lights.csv` (CAND, stride12, 12 phases) and `results/d18_mot17_lk8.csv` (BASE, stride8, 8 phases); sentinels −1e9 / +1e9 / +1e9.
- Determinism: the Task 1 smoke runs one train sequence, phase 0, twice with attempt 01 and requires identical tracker files.

## Review Focus

- "light", "lightb", "lk", "sot", "sotg" outputs unchanged: golden tests pass, plus one train sequence's `--tracker light` (configs/d10_attempt01.json) tracker file byte-identical to HEAD before the change (smoke).
- "lights" with `light_at` = [1..11] (dict passed directly) equals "light" byte for byte on a synthetic sequence and on one real train sequence, phase 0; its `light_frames` equals "light"'s.
- `light_frames` on a synthetic stride-12 schedule with `light_at` [6]: exactly the count of non-call frames t ≥ 2 with since 6; on frames with since ≠ 6 no `snap_boxes` call (a stub light cache whose boxes would move tracks shows no move there).
- `parse_lights_config`: missing or unknown key, carrier other than "lights", `light_at` empty, unsorted, duplicated, containing 0, 12 or a bool → error; attempt 01 valid.
- G-0041, G-0042, G-0044 and proxy-d18 on hand-built files equal direct numpy computations; sentinel cases (wrong phase counts, missing timing job, missing cache_ms sequence); pin guard fixture cases as pin_guard17 with the G-0041 heading; static test: `d18_mot17.sh` passes the guard literals, writes cache_ms only after the guard and the manifest check, and has no override.

---

### Task 1: carrier "lights", config, run_schedules

**Files:** modify `sdb/track.py`, `sdb/run_schedules.py`; create `configs/d18_attempt01.json`; tests in `tests/test_track.py`, `tests/test_run_schedules.py`.

- [ ] Failing tests first (RED shown): Review Focus lines 1–4.
- [ ] Implement.
- [ ] Smoke (train only, scratch runs dir): `--tracker light` (configs/d10_attempt01.json) on the first sorted train sequence, phase 0, before and after the change: byte-identical; "lights" with light_at [1..11] equals "light" there; `--tracker lights` attempt 01 on the same sequence twice: identical tracker files; report light_frames and frames, no metric values.
- [ ] Full suite PASS; commit.

### Task 2: gate modes, scripts

**Files:** modify `sdb/gate_stats.py`; create `scripts/d18_attempt.sh`, `scripts/d18_pin_guard.sh`, `scripts/d18_mot17.sh`; tests in `tests/test_gate_stats.py`, new `tests/test_d18_scripts.py`.

- [ ] Failing tests first (RED shown): Review Focus line 5.
- [ ] Implement (scripts adapted from the D17 ones).
- [ ] Full suite PASS; commit. Report the exact Task 3 and 4 commands.

### Task 3: dev attempts (Orchestrator, long jobs)
- [ ] `scripts/d18_attempt.sh 01`; log in `research/designs/2026-11-30-sparse-light-carrier.iterations.md` (proxy values, pin_ok, light_frames share, wall time, HOTA, DetA, AssA, MOTA, IDSW against LK stride 8 and against D10 (results/d15_dev_d10.csv); exploratory). Commit CSV and metas.
- [ ] pin_ok True: pin Ruling "D18: configs/d18_attemptNN.json pinned for G-0041, G-0042 and G-0044", quoting the config sha256 and the attempt meta's git_commit. Else attempt 02, then 03 (OC-145: one change, one light frame per interval; OC before the run). After 3 without pin_ok: `Direction-closed` negative, Goal 12 `Concept-review`, stop.
- [ ] Past 2026-12-05 with runs unfinished: stop, ask the owner (OC-146).

### Task 4: MOT17 gates (Orchestrator)
- [ ] After the pin Ruling: `scripts/d18_mot17.sh NN` (long job). Done = exit 0, 56 + 84 rows (7 × 8, 7 × 12), A == B, metas checked, cache_ms has 7 rows. Commit.
- [ ] `gate_check.py check` (the withdrawn G-0043's schema error is the known residual, Ledger Ruling 2026-11-30); evaluate G-0041, G-0042, G-0044 once each with a blind recompute; `Gate-evaluated` entries.
- [ ] Results-critique, outcome note, claim audit, `Direction-closed`, Goal 12 `Concept-review`.
