# D4 Windowed-Budget Appearance Trigger Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution mode:** subagent-driven-development for Task 1 (code); Tasks 2–3 run by the Orchestrator (gates, long jobs, results text: not lite mode). Orchestrator call under delegation (OC-034).

**Goal:** Add a 128-frame windowed-budget schedule driven by the D3 appearance signal, iterate it on 5 train dev sequences (≤ 10 attempts), and, if an attempt meets the dev proxy, evaluate G-0010..G-0012 once on DanceTrack val.

**Architecture:** `sdb/trigger.py` gains `WindowedTrigger` and the config rule `windowed_app`. `FrameState` gains `n_frames` (filled by `run_sequence`, no tracking change). `sdb/run_schedules.py` builds `WindowedTrigger` + `AppSignal` for that rule with `--tracker lk`. `scripts/d4_attempt.sh` mirrors `scripts/d3_attempt.sh`.

**Tech Stack:** as D3.

**Spec:** research/designs/2026-11-05-windowed-appearance-trigger.md. Gates: research/gates/G-0010.toml, G-0011.toml, G-0012.toml.

## Global Constraints

- Val is not downloaded, read or scored before an attempt meets the dev proxy and its pin `Ruling` naming G-0010..G-0012 is committed.
- Dev: train1 dancetrack0006, 0008, 0012, 0032, 0051; detections `runs/dets/train1`; dev base `results/d1_dev_base.csv`.
- LK tracker and `AppSignal` unchanged; adding `n_frames` to `FrameState` must leave `run_sequence` rows byte-identical (golden test).
- `WindowedTrigger(tau, phi, W=128, A=8, B=2, min_gap=8, max_gap=32, budget=16)`, one instance per sequence, called once per frame from frame 2 (frame 1 is always a call, made by `run_sequence`). Windows cover frames 2..W+1, W+2..2W+1, …; a full window allows A calls, a last window of r < W frames allows floor(r/16). At frame t: `e` = frames of the current window elapsed including t; `used` = calls already made in this window; `left = allowance − used`; `frames_left` = frames of the window remaining including t; `since = st.frames_since_call` (frames since the last call, excluding t). Call iff `left > 0` and any of:
  - (i) `since + 1 ≥ min_gap` and `used < e // 16 + B` and (no reported tracks or fraction of reported `track_confs` < τ is ≥ φ);
  - (ii) `since + 1 ≥ max_gap`;
  - (iii) `frames_left ≤ left × min_gap` and `since + 1 ≥ max(1, frames_left // left)`.
- Total calls on an n-frame sequence must equal at most 1 + floor((n − 1)/16) (validity); with these rules the allowance is spent unless a window cannot fit it.
- Rule `windowed_app` config keys: `rule, tau, phi, budget, W, A, B, min_gap, max_gap, embed_model, embed_device`; reject unknown keys, null τ, budget ≠ 16, A ≠ W // 16, unknown embed model/device; requires `--tracker lk`. D1, D2, D3 configs parse unchanged.
- Attempt 1: τ = 0.811842942237854, φ = 0.25, W = 128, A = 8, B = 2, min_gap = 8, max_gap = 32, embed ResNet-18 ImageNet on CUDA.
- Dev proxy, selection, N = 10, duplicate runs (`scripts/ab_check.sh`, ≤ 4 workers), iteration log `research/designs/2026-11-05-windowed-appearance-trigger.iterations.md`, timing only in `<out>.timing.json`: as D3.

## Review Focus

- A sequence whose length leaves a last window of r frames with r % 16 == 0, < 16, and > 16: calls ≤ 1 + floor((n − 1)/16) and equal to it when the rule never fires (test n = 2, 17, 129, 130, 145, 257, 1203).
- Rule always true: calls stay within per-window allowance and min_gap; never two calls closer than min_gap except through catch-up spacing (test).
- Rule never true: calls spaced at most max_gap apart and the allowance spent (catch-up), with no consecutive-frame bursts (test: no two calls 1 frame apart for n ≥ 129 when the rule never fires).
- A window boundary right after a call: min_gap counts across the boundary (test).
- `n_frames` absent or 0 in a hand-built `FrameState` (old callers): WindowedTrigger raises a clear error rather than mis-sizing windows (test).

---

### Task 1: WindowedTrigger, `windowed_app` rule, runner and attempt script

**Files:**
- Modify: `sdb/track.py` (`FrameState.n_frames: int = 0`, set in `run_sequence`; same in `sdb/kalman.py` for consistency), `sdb/trigger.py`, `sdb/run_schedules.py`, `sdb/calibrate_tau.py` (accept the rule; τ statistic unchanged)
- Create: `scripts/d4_attempt.sh`, `configs/d4_attempt01.json`
- Test: `tests/test_trigger.py`, `tests/test_run_schedules.py`, `tests/test_track.py`

**Interfaces:**
- Consumes: `FrameState`, `AppSignal`, `Embedder`, `parse_trigger_config`, `split_trigger_params`, `scripts/ab_check.sh`.
- Produces: `class WindowedTrigger` with `__call__(st: FrameState) -> bool` and counters `calls`, `window_calls`; `parse_trigger_config` returns params for `windowed_app`; `split_trigger_params` returns (WindowedTrigger kwargs, embed cfg); runner picks `WindowedTrigger` for that rule; `scripts/d4_attempt.sh NN` (runs under `runs/d4_dev/`, outputs `results/d4_dev_attemptNN.csv`, checks the rule is `windowed_app`, base meta tracker absent or "lk", dets sha equal to base, A/B, validity, proxy).

- [ ] **Step 1: Write the failing tests** for every Review Focus line, plus `test_parse_windowed_config` (accept/reject cases above, D1/D2/D3 configs unchanged) and `test_windowed_cap_lk_app` (CPU embedder, conftest fixture, cap respected).
- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_trigger.py tests/test_run_schedules.py tests/test_track.py -v` — Expected: new tests FAIL.
- [ ] **Step 3: Implement.** Smoke run: dancetrack0012 and dancetrack0032, scratch config (attempt-1 numbers) under `runs/scratch/`, `--workers 2`; report command, wall time, calls per sequence vs cap, gap min/median/max; stop.
- [ ] **Step 4: Run** the full suite — Expected: PASS.
- [ ] **Step 5: Commit** `git add sdb scripts/d4_attempt.sh configs/d4_attempt01.json tests && git commit -m "D4: WindowedTrigger, windowed_app rule, attempt script"`.

### Task 2: Determinism and dev iteration (Orchestrator)

- [ ] Duplicate smoke run on dancetrack0032 with the attempt-1 config: A == B (CSV and tracker files).
- [ ] Attempts 01..10 as in D3: change and reason committed first; `scripts/d4_attempt.sh NN` in the background; accept only exit 0; commit outputs; record proxy lines; diagnosis before each next change (call gaps; rule / max-gap / catch-up counts; committed under `research/diagnostics/`).
- [ ] First attempt meeting the proxy: Ledger `Ruling` pinning it, naming G-0010..G-0012; then Task 3. Ten without (or the owner closes): `Direction-closed`, outcome note, claim audit.

### Task 3: Val gate (Orchestrator)

- [ ] Download `val.zip` (sha256 `90ba30973761ce0b81a9654c11086d87537392475ac8bc666d842e645641277c`), record it; detection cache twice within tolerance.
- [ ] `run_schedules --tracker lk --schedules every stride16 trigger --trigger-config <pinned>` on 25 val sequences, twice, A == B → `results/d4_val_gate.csv`; validity; commit.
- [ ] Evaluate G-0010..G-0012 once each with blind recompute, then results-critique, claim audit, outcome note, Ledger, process log.
