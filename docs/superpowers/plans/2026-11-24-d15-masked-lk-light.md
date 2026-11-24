# D15 Light Carrier with the Background-Masked LK Step (SportsMOT) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution mode:** subagent-driven-development for Task 1 (code). Tasks 2–4 are done by the Orchestrator: the dev base, the attempts and val are long jobs; then the gate evaluation and the results text.

**Step 4 answers (research-cycle):** the plan evaluates gates (G-0032, G-0033, G-0034); it runs long jobs (research-orchestrator:long-job); it has 4 tasks; it changes results text. So it is not lite mode. There are no parallel variants (attempts run one at a time).

**Goal:** Add carrier "lightb" (the "lkb" step, then the "light" snap), run the D10 dev base and up to 3 dev attempts on the 45 SportsMOT train sequences under the pin rule, and, if one is pinned, evaluate G-0032, G-0033 and G-0034 once on SportsMOT val.

**Architecture:**
- `sdb/track.py` `run_sequence(carrier="lightb")`: on frame t ≥ 2, exactly the "lkb" branch (`background_motion` from all track boxes before the step, `masked_flow_box` per track, the lkb timing counters); on non-call frames, exactly the "light" snap branch with the D10 keys (its timing counters). `parse_lightb_config(path) -> (dict, sha256)`: keys exactly `carrier` ("lightb"), the D10 keys of `parse_light_config` (same checks) and `bg_tol`, `fg_min` (same checks as lkb). Carrier "light", "lkb", "lk", "lkv" unchanged.
- `sdb/run_schedules.py`: `--tracker lightb` needs `--light-dets` and `--carrier-config` (as light); meta `tracker` "lightb", `carrier_config_sha256`, `light_dets_sha256`; timing keys of both parents summed.
- `sdb/gate_stats.py`: modes `G-0032`, `G-0033`, `G-0034` (`CAND BASE`; `_d14_diffs` statistics with seed 20261124) and `proxy-d15 BASE CAND` (the same three values on dev, then `pin_ok`).
- Scripts (copies of the d14/d10 patterns): `scripts/d15_base.sh`, `scripts/d15_attempt.sh NN`, `scripts/d15_pin_guard.sh` (`pin_guard15 LEDGER CONFIG ATTEMPT_CSV`), `scripts/d15_val.sh NN`.
- Config `configs/d15_attempt01.json`.

**Tech Stack:** as D13 (Python 3, numpy, OpenCV LK, TrackEval, bash).

**Spec:** research/designs/2026-11-24-masked-lk-light.md (with research/decisions-log.md OC-115..OC-119). Gates: research/gates/G-0032.toml, G-0033.toml, G-0034.toml.

## Global Constraints

- Data: dev `data/sportsmot/train` (45 sequences, `ls | LC_ALL=C sort`), caches `runs/dets/sportsmot_train`, `runs/dets_light/sportsmot_train`; gate `data/sportsmot/val` (third use), caches `runs/dets/sportsmot_val`, `runs/dets_light/sportsmot_val`. Nothing in D15 touches val before the pin Ruling naming G-0032.
- Attempt 01 config: `{"carrier": "lightb", "light_model": "mobilenet_v3_large_fpn", "light_score": 0.5, "snap_iou": 0.5, "snap": "replace", "amb_iou": 0.3, "bg_tol": 1.0, "fg_min": 0.25}`. Later attempts change exactly one of bg_tol, fg_min.
- Every run: stride12 only, 12 phases, 45 sequences (540 rows), `--workers 4`, `taskset -c 0-6,8-11`, A and B with CSV and tracker files A == B (`scripts/ab_check.sh`), resumable with `D15_RESUME=1` (as D14). One run at a time.
- Dev base (`scripts/d15_base.sh`): `--tracker light --carrier-config configs/d10_attempt01.json` → `results/d15_dev_d10.csv` (B in `runs/d15_dev/check/`); then print `equal` if its columns schedule, phase, seq, calls, frames, HOTA, DetA, AssA, MOTA, IDF1, IDSW equal `results/d10_dev_attempt01.csv` row for row, else `differ N` (N rows); either way exit 0 if A == B.
- Dev attempt (`scripts/d15_attempt.sh NN`): `--tracker lightb --carrier-config configs/d15_attemptNN.json` → `results/d15_dev_attemptNN.csv`; metas: tracker "lightb", config sha, dets_sha256 and light_dets_sha256 equal to the base's; then `gate_stats proxy-d15 results/d15_dev_d10.csv results/d15_dev_attemptNN.csv`.
- `proxy-d15 BASE CAND` prints `hota_ci_lower <v>`, `mota_mean <v>`, `idsw_mean <v>`, then `pin_ok True|False` last; pin_ok = hota_ci_lower > 0 and mota_mean > 0 and idsw_mean ≤ 0. Same diffs, seed and resampling as G-0032..G-0034; invalid files → the gate sentinels and pin_ok False.
- Gates (seed 20261124, 10,000 resamples, `numpy.random.default_rng(seed).integers(0, 45, size=(10000, 45))`, `numpy.percentile(m, 2.5)`): G-0032 > 0, G-0033 > 0, G-0034 ≤ 0, on `results/d15_val_lightb.csv` (CAND) and `results/d15_val_d10.csv` (BASE); sentinels −1e9 (G-0032, G-0033), +1e9 (G-0034).
- Pin guard `pin_guard15 LEDGER CONFIG ATTEMPT_CSV`: 0 only if CONFIG and ATTEMPT_CSV.meta.json exist (else 2); LEDGER has a heading `^## .* · Ruling · .*pinned for G-0032`; that entry quotes CONFIG's sha256 and the attempt meta's `git_commit` (a 40-hex run not inside a longer hex run); the meta's `carrier_config_sha256` equals CONFIG's sha256; `git diff --quiet <commit> HEAD -- sdb ':(exclude)sdb/gate_stats.py'`. Else 5 with a message.
- Val (`scripts/d15_val.sh NN`): guard with `research/LEDGER.md`, `configs/d15_attemptNN.json`, `results/d15_dev_attemptNN.csv` as literals (no env override); refuse on a dirty `sdb scripts configs`; arms in order d10_A, d10_B (`--tracker light --carrier-config configs/d10_attempt01.json` → `results/d15_val_d10.csv`), lightb_A, lightb_B (→ `results/d15_val_lightb.csv`); metas checked (trackers, config shas, dets_sha256 and light_dets_sha256 equal across the four and to `results/d10_val_gate.csv.meta.json`); ab_check for both arms; then the OC-117 check: `equal` or `differ N` against `results/d10_val_gate.csv` on the columns above, printing no metric value.

## Review Focus

- "lightb" with the mask never taken (config dict with fg_min > 1 passed to `run_sequence` directly) gives tracker output byte-identical to "light" on a real train sequence, phase 0 (test).
- "light" and "lkb" outputs unchanged: existing golden tests pass, plus one train sequence's `--tracker light` (D10 config) and `--tracker lkb` (D13 config) tracker files byte-identical to those written by HEAD before the change (smoke, recorded in the report).
- `parse_lightb_config`: a missing or unknown key, `carrier` other than "lightb", bg_tol 0, fg_min 0 or 1.5, a bool value → error; attempt 01 valid (tests).
- `proxy-d15` and G-0032..G-0034 on hand-built 45-sequence files equal direct numpy computations with seed 20261124 (not 20261117); a stride8 row is ignored; one missing phase or a different sequence set → sentinels and pin_ok False (tests).
- Pin guard: pass; no heading; sha not quoted; commit not quoted; meta config sha differs; `sdb/track.py` changed after the commit → refused; only `sdb/gate_stats.py` changed → accepted (fixture repo tests). Static test: `d15_val.sh` passes the three literals and has no `${D15_LEDGER` or similar override.

---

### Task 1: lightb carrier, config, gate modes, scripts

**Files:** modify `sdb/track.py`, `sdb/run_schedules.py`, `sdb/gate_stats.py`; create `scripts/d15_base.sh`, `scripts/d15_attempt.sh`, `scripts/d15_pin_guard.sh`, `scripts/d15_val.sh`, `configs/d15_attempt01.json`; tests in `tests/test_track.py`, `tests/test_run_schedules.py`, `tests/test_gate_stats.py`, new `tests/test_d15_scripts.py`.

**Interfaces:** `parse_lightb_config(path: Path) -> tuple[dict, str]`; `run_sequence(..., carrier="lightb", carrier_cfg=cfg, light_dets=..., timing=t)`; `python -m sdb.gate_stats G-0032 CAND BASE` (also G-0033, G-0034) prints `repr(value)` last; `python -m sdb.gate_stats proxy-d15 BASE CAND`; bash `pin_guard15 LEDGER CONFIG ATTEMPT_CSV`.

- [ ] Failing tests first (RED shown): the Review Focus lines.
- [ ] Implement.
- [ ] Smoke (not a long job, train only, scratch runs dir, never committed): before and after the change, `--tracker light` (configs/d10_attempt01.json) and `--tracker lkb` (configs/d13_attempt01.json) on the first sorted train sequence, phase 0: byte-identical. `--tracker lightb` with attempt 01 on the same sequence and on the largest train sequence, phase 0: exit 0; report the lkb and snap counters, no metric values. Report the exact Task 2 and 3 commands.
- [ ] Full suite PASS; commit.

### Task 2: dev base (Orchestrator, long job)
- [ ] `scripts/d15_base.sh`. Done = exit 0, 540 rows, A == B; record the `equal` / `differ N` line in the process log. Commit the CSV and metas.

### Task 3: dev attempts (Orchestrator, long jobs)
- [ ] `scripts/d15_attempt.sh 01`; log in `research/designs/2026-11-24-masked-lk-light.iterations.md`: the proxy values, pin_ok, the masked share, snap_pairs against the base, HOTA, DetA, AssA, MOTA, IDSW against the base (exploratory). Commit CSV and metas.
- [ ] pin_ok True: pin Ruling "D15: configs/d15_attemptNN.json pinned for G-0032, G-0033 and G-0034", quoting the config sha256 and the attempt meta's git_commit; commit. Else attempt 02, then 03 (one of bg_tol, fg_min changed; value and reason in the iteration log and an OC before the run). After 3 without pin_ok: `Direction-closed` negative, `Concept-review` for Goal 10, stop.
- [ ] Past 2026-11-30 with runs unfinished: stop, ask the owner (OC-118).

### Task 4: val gates (Orchestrator)
- [ ] After the pin Ruling: `scripts/d15_val.sh NN` (long job). Done = exit 0, 540 + 540 rows per arm, A == B, metas checked; record the OC-117 line. Commit.
- [ ] `gate_check.py check`; evaluate G-0032, G-0033 and G-0034 once each with a blind recompute; `[result]` via `gate_check.py evaluate`; `Gate-evaluated` entries.
- [ ] Results-critique, outcome note (DetA and per-metric CIs reported), claim audit, `Direction-closed`, Goal 10 `Concept-review` (K = 1).
