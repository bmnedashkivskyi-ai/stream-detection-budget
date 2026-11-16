# D13 Background-Masked LK (SportsMOT) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution mode:** subagent-driven-development for Task 1 (code). Tasks 2–3 are done by the Orchestrator: attempts and val are long jobs; then the gate evaluation and the results text.

**Step 4 answers (research-cycle):** the plan evaluates gates (G-0026, G-0027, G-0028); it runs long jobs (research-orchestrator:long-job); it has 3 tasks; it changes results text. So it is not lite mode. There are no parallel variants.

**Goal:** Iterate the background-masked LK carrier at stride 12 on the 45 SportsMOT train sequences (≤ 10 attempts) under the owner's pin rule. If an attempt is pinned, evaluate G-0026, G-0027 and G-0028 once on SportsMOT val.

**Architecture:**
- `sdb/track.py`:
  - `background_motion(prev, cur, boxes) -> np.ndarray (2,) | None`: median forward-backward-checked LK displacement (flow scale) of the frame grid outside all boxes; None with fewer than 8 kept points.
  - `masked_flow_box(prev, cur, box, bg, bg_tol, fg_min) -> (new_box, conf, fb, masked: bool)`: the `flow_box` grid and checks; the foreground rule below; `flow_box`'s result when bg is None or the rule does not apply.
  - `run_sequence(carrier="lkb")`: per frame t ≥ 2, bg once from all track boxes before the step, then `masked_flow_box` per track.
  - `parse_lkb_config(path)`; carrier "lk" and "lkv" output byte-identical.
- `timing` per job: `lk_steps`, `bg_frames` (frames t ≥ 2 with tracks where bg exists), `masked_steps`.
- `sdb/run_schedules.py`: `--tracker lkb` with `--carrier-config` (as lkv); meta `tracker` "lkb", `carrier_config_sha256`; the timing keys summed.
- `sdb/gate_stats.py`: modes `G-0026`, `G-0027`, `G-0028` (`CAND LK`), the statistics of G-0020/G-0021/G-0022.
- New scripts `scripts/d13_attempt.sh NN` and `scripts/d13_val.sh CONFIG`, copies of the d12 scripts (OC-111) with `--tracker lkb`, `D13_RESUME`, outputs `results/d13_dev_attemptNN.csv` / `results/d13_val_gate.csv`, pin grep `^## .* · Ruling · .*pinned for G-0026` plus the OC-108 sdb-tree binding; no `D13_LEDGER` override (test the guard by a function or fixture that cannot redirect a real run).
- New config `configs/d13_attempt01.json`.

**Tech Stack:** as D12.

**Spec:** research/designs/2026-11-16-background-masked-lk.md (with research/decisions-log.md OC-109..OC-111). Gates: research/gates/G-0026.toml, G-0027.toml, G-0028.toml.

## Global Constraints

- Data: dev `data/sportsmot/train` (45 sequences, sorted listing), R50 cache `runs/dets/sportsmot_train`; gate `data/sportsmot/val`, second use, cache `runs/dets/sportsmot_val`. No D13 run touches val before the pin Ruling naming G-0026.
- Config `configs/d13_attemptNN.json`: exactly `carrier` ("lkb"), `bg_tol` (> 0, finite; px per frame at flow scale), `fg_min` (0 < x ≤ 1); bools rejected. Attempt 01: `{"carrier": "lkb", "bg_tol": 1.0, "fg_min": 0.25}` (bg_tol may be halved once by the OC-110 pre-flight).
- Background grid: 24 × 14 points at flow scale, x from 0.03·W to 0.97·W, y from 0.03·H to 0.97·H (W, H of the flow-scale frame); a point is dropped if it lies inside (inclusive) any track box scaled by FLOW_SCALE (all tracks, misses included, boxes before this frame's step); LK with LK_PARAMS forward and backward, kept if both statuses are 1 and the forward-backward error < FB_MAX; bg = median displacement of kept points; fewer than 8 kept: bg = None.
- Track step: grid, forward-backward check and MIN_POINTS as `flow_box`; kept = points passing the check; fg = kept points with |displacement − bg| > bg_tol (Euclidean, flow scale). If bg is not None and len(fg) ≥ max(MIN_POINTS, fg_min · len(kept)): centre moves by the median displacement of fg, scale = median pairwise distance ratio over fg clipped to [0.8, 1.25] (as `flow_box`), masked = True; else exactly `flow_box`'s output, masked = False. conf = share of kept points over the whole grid (as `flow_box`).
- Dev attempts: lkb stride12, 12 phases, 45 sequences, A/B → `results/d13_dev_attemptNN.csv`; pin check `gate_stats proxy-d11 results/d10_dev_base.csv results/d13_dev_attemptNN.csv` prints `pin_ok True` last; N = 10, one change of bg_tol or fg_min per attempt; iteration log `research/designs/2026-11-16-background-masked-lk.iterations.md`.
- Gates G-0026 (HOTA, 95% paired bootstrap CI lower bound, seed 20261113, 10,000 resamples, > −1), G-0027 (mean IDSW difference ≤ 0), G-0028 (mean MOTA difference ≥ 0): `results/d13_val_gate.csv` stride12 12-phase means vs `results/d10_val_lk.csv` (sha256 9616dbce1f2ff5ab94ef7a251886851ddf9e46f982e3ee77616f9f4d4de9b8ab) stride8 8-phase means, 45 sequences; ∓1e9 when a sequence misses a phase.
- Every run: ≤ 4 workers, one thread per worker, `taskset -c 0-6,8-11` (OC-103); CSVs and tracker files A == B.

## Review Focus

- Carrier "lk" and "lkv" output unchanged: existing golden tests pass; one train sequence's `--tracker lk` tracker file equals `runs/d10_dev/base_A/stride12_p0/<seq>.txt` (smoke).
- bg is None (fewer than 8 background points, e.g. track boxes covering the frame): the step equals `flow_box` exactly (test).
- Camera-following case: all kept points move with bg (|d − bg| ≤ bg_tol for all): fg empty → `flow_box` exactly (test).
- Person moving against a static background: synthetic frames where a textured patch moves 4 px and the background is still: bg ≈ 0, the masked step moves the box by the patch's motion while plain `flow_box` (grid half on background) moves it less (test).
- fg exactly at the threshold: len(fg) == max(MIN_POINTS, fg_min · len(kept)) → masked (≥) (test); a point with |d − bg| == bg_tol is not foreground (strict >) (test).

---

### Task 1: lkb carrier, config, gate modes, scripts, pre-flight

**Files:**
- Modify `sdb/track.py`, `sdb/run_schedules.py`, `sdb/gate_stats.py`.
- Create `scripts/d13_attempt.sh`, `scripts/d13_val.sh`, `configs/d13_attempt01.json`.
- Test `tests/test_track.py`, `tests/test_run_schedules.py`, `tests/test_gate_stats.py`.

**Interfaces:**
- `background_motion(prev: np.ndarray, cur: np.ndarray, boxes: np.ndarray (N,4) full-res) -> np.ndarray (2,) | None` (flow-scale px).
- `masked_flow_box(prev, cur, box: np.ndarray (4,), bg: np.ndarray (2,) | None, bg_tol: float, fg_min: float) -> tuple[np.ndarray (4,), float, np.ndarray, bool]`.
- `parse_lkb_config(path: Path) -> tuple[dict, str]`.
- `run_sequence(..., carrier="lkb", carrier_cfg=cfg, timing=t)`; `timing["lk_steps"]`, `["bg_frames"]`, `["masked_steps"]`; `summarize_timing` copies them.
- `gate_stats` modes `G-0026 CAND LK`, `G-0027 CAND LK`, `G-0028 CAND LK`.

- [ ] Failing tests: the Review Focus lines; config parsing (missing/unknown key, bg_tol 0, fg_min 0, fg_min 1.5, bool rejected; attempt 01 valid); G-0026..G-0028 equal G-0020..G-0022 on the same hand-built files and give ∓1e9 when a sequence misses a phase; the d13_val.sh pin guard (Ruling heading, config sha, sdb tree) on fixtures without any env override that a real run could use. RED shown before the implementation.
- [ ] Implement. Pre-flight smoke (OC-110), not a long job: 3 train sequences (the first three of the sorted listing), phase 0, `--tracker lkb` with attempt 01's config; report lk_steps, bg_frames, masked_steps and masked_steps / lk_steps; no evaluation numbers read. The same sequences with `--tracker lk` byte-identical to the D10 base tracker files. Report the exact Task 2 command.
- [ ] Full suite PASS; commit.

### Task 2: dev iteration (Orchestrator)
- [ ] Apply OC-110: masked share < 0.05 → halve bg_tol in `configs/d13_attempt01.json` before any attempt (record the OC).
- [ ] `scripts/d13_attempt.sh NN`, A/B (long job). Log: the five proxy statistics and pin_ok; masked share; HOTA, DetA, AssA, IDSW, MOTA against LK stride 8 and stride 12.
- [ ] Next attempt: one change of bg_tol or fg_min. Stop at the first pin_ok True (pin Ruling naming G-0026, G-0027, G-0028, quoting the config sha256 and the attempt's git commit), or at N = 10 (`Direction-closed` negative, then `Concept-review` at K = 2).

### Task 3: val gates (Orchestrator)
- [ ] After the pin Ruling: `scripts/d13_val.sh configs/d13_attemptNN.json`.
- [ ] Evaluate G-0026, G-0027 and G-0028 once each, with a blind recompute.
- [ ] Results-critique, claim audit, the outcome note, `Direction-closed`, and the Goal 08 `Concept-review`.
