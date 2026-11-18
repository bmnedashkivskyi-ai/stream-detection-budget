# D14 Background-Masked LK vs LK Stride 12 (SportsMOT val) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution mode:** subagent-driven-development for Task 1 (code). Tasks 2 and 3 are done by the Orchestrator: the val run is a long job, then the gate evaluation and the results text.

**Step 4 answers (research-cycle):** the plan evaluates gates (G-0029, G-0030, G-0031); it runs a long job (research-orchestrator:long-job); it has 3 tasks; it changes results text. So it is not lite mode. There are no parallel variants.

**Goal:** Run plain LK and the lkb carrier (configs/d13_attempt01.json) at stride 12 on the 45 SportsMOT val sequences, each twice with A == B, and evaluate G-0029, G-0030 and G-0031 once.

**Architecture:**
- `sdb/gate_stats.py`: modes `G-0029`, `G-0030`, `G-0031` (`CAND LK12`). Per sequence: mean of `col` over the 12 stride12 rows of CAND minus mean over the 12 stride12 rows of LK12 (`_hota_by_phase(path, "stride12", 12, col)` for both). G-0029: HOTA, bootstrap CI lower with seed 20261117. G-0030: mean MOTA difference. G-0031: mean IDSW difference. If either file is invalid, or the sequence sets differ or are not 45: −1e9 (G-0029, G-0030) or +1e9 (G-0031).
- `scripts/d14_pin_guard.sh`: defines `pin_guard14 LEDGER CONFIG`, sourced by `scripts/d14_val.sh`.
- `scripts/d14_val.sh`: the val run, both arms, A/B. No arguments; the config is `configs/d13_attempt01.json`.
- No change to `sdb/track.py` or `sdb/run_schedules.py`; no change to any `configs/` file.

**Tech Stack:** as D13 (Python 3, numpy, OpenCV LK, TrackEval, bash).

**Spec:** research/designs/2026-11-17-masked-lk-vs-lk12.md (with research/decisions-log.md OC-113, OC-114). Gates: research/gates/G-0029.toml, G-0030.toml, G-0031.toml.

## Global Constraints

- Gate data: `data/sportsmot/val`, 45 sequences (`ls | LC_ALL=C sort`), R50 cache `runs/dets/sportsmot_val`, second use of SportsMOT val. Nothing touches val before the pin Ruling naming G-0029.
- Arms, stride12 only, 12 phases, `--workers 4`, `taskset -c 0-6,8-11`, each pass A and B with CSV and tracker files A == B (`scripts/ab_check.sh`):
  - LK: `--tracker lk` → `results/d14_val_lk12.csv` (B: `runs/d14_val/check/d14_val_lk12_B.csv`), runs `runs/d14_val/lk12_A`, `lk12_B`;
  - candidate: `--tracker lkb --carrier-config configs/d13_attempt01.json` → `results/d14_val_lkb.csv` (B in the same check dir), runs `runs/d14_val/lkb_A`, `lkb_B`.
  - 540 data rows per CSV. Metas: tracker "lk" or "lkb" as expected; the lkb metas' `carrier_config_sha256` = 3733d9533811f55ef2b95ba98a8deed19ae8c621c54cff40b9ce0c3320c7444c; `dets_sha256` equal across all four CSVs and equal to `results/d10_val_lk.csv.meta.json`'s.
  - `D14_RESUME=1`: as D13 (a pass with `<runs>.state/fingerprint.json` is resumed with `--resume`; otherwise the pass starts fresh).
- Pin guard (`pin_guard14`), returns 0 only if:
  - CONFIG exists (else 2);
  - LEDGER has a heading `^## .* · Ruling · .*pinned for G-0029`;
  - that entry (from the heading to the next `## `) quotes CONFIG's sha256 and the 40-hex commit ac681d10e803004711d53dd950a0dd6f86cd168e (a 40-hex run not part of a longer hex run, as D13);
  - `git diff --quiet <commit> HEAD -- sdb ':(exclude)sdb/gate_stats.py'` holds.
  - Else it returns 5 with a message. `d14_val.sh` passes `research/LEDGER.md` as a literal, with no env override. It also refuses when `git status --porcelain -- sdb scripts configs` is non-empty.
- Gates (seed 20261117, 10,000 resamples, `numpy.random.default_rng(seed).integers(0, 45, size=(10000, 45))`, `numpy.percentile(m, 2.5)`): G-0029 > 0, G-0030 > 0, G-0031 ≤ 0, on `results/d14_val_lkb.csv` (CAND) and `results/d14_val_lk12.csv` (LK12).

## Review Focus

- Sequence-set mismatch (the LK12 file is missing a sequence): the G-0029..G-0031 sentinels, not a value over 44 sequences (test).
- A stride8 row or another schedule in either file is ignored (test).
- G-0029 on hand-built files equals an independent numpy computation with seed 20261117, not 20261113 (test).
- Pin guard: a change in `sdb/track.py` after the commit is refused; a change only in `sdb/gate_stats.py` is accepted (tests, fixture repo).
- `d14_val.sh` has no env variable that redirects the Ledger or the config (static test, as `test_val_script_hardcodes_the_ledger_and_has_no_env_override`).

---

### Task 1: gate modes, pin guard, val script

**Files:** modify `sdb/gate_stats.py`; create `scripts/d14_pin_guard.sh`, `scripts/d14_val.sh`; tests in `tests/test_gate_stats.py` and a new `tests/test_d14_scripts.py`.

**Interfaces:** `gate_stats` CLI `python -m sdb.gate_stats G-0029 CAND LK12` prints `repr(value)` last (also G-0030, G-0031); `compute("G-0029", [cand, lk12]) -> [float]`. Bash `pin_guard14 LEDGER CONFIG`.

- [ ] Failing tests first (RED shown): the Review Focus lines. Hand-built 45-sequence files give G-0029, G-0030 and G-0031 equal to direct numpy computations. Sentinels when either file has 11 phases for one sequence, or when the sequence sets differ. Pin guard fixtures as `tests/test_d13_scripts.py` (pass; no heading; sha not quoted; no commit; unknown commit; sdb/track.py changed → refused; only sdb/gate_stats.py changed → accepted; missing config). Static test: `d14_val.sh` sources `d14_pin_guard.sh`, passes `research/LEDGER.md` literally, has no `${D14_LEDGER` or similar override, and names `configs/d13_attempt01.json`.
- [ ] Implement.
- [ ] Smoke run (not a long job, not on val): the `run_schedules` commands of both arms on 2 SportsMOT **train** sequences (the first and the largest of the sorted listing), phase-limited if `run_schedules` allows it. They go to a scratch runs dir and are never committed; this checks the arguments only. Report the exact Task 2 command.
- [ ] Full suite PASS; commit.

### Task 2: val run (Orchestrator, long job)
- [ ] Pin Ruling: heading "D14: configs/d13_attempt01.json pinned for G-0029, G-0030 and G-0031", quoting the sha256 and commit ac681d10e803004711d53dd950a0dd6f86cd168e, citing the owner's Goal 09 and D14 Rulings; commit.
- [ ] `scripts/d14_val.sh` in the background (long-job). Done = exit 0, 540 + 540 rows per arm, A == B, metas checked. Commit both CSVs and their metas.

### Task 3: gates (Orchestrator)
- [ ] `gate_check.py check`; evaluate G-0029, G-0030 and G-0031 once each with a blind recompute; `[result]` via `gate_check.py evaluate`; `Gate-evaluated` entries.
- [ ] Results-critique, outcome note with DetA and per-metric CIs reported, claim audit, `Direction-closed`, Goal 09 closure (K = 1: Concept-review if negative).
