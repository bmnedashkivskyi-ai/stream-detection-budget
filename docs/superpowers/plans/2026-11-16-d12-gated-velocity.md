# D12 Confidence-Gated Velocity LK (SportsMOT) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution mode:** subagent-driven-development for Task 1 (code). Tasks 2–3 are done by the Orchestrator: attempts and val are long jobs; then the gate evaluation and the results text.

**Step 4 answers (research-cycle):** the plan evaluates gates (G-0023, G-0024, G-0025); it runs long jobs (research-orchestrator:long-job); it has 3 tasks; it changes results text. So it is not lite mode. There are no parallel variants.

**Goal:** Iterate the confidence-gated velocity LK carrier at stride 12 on the 45 SportsMOT train sequences (≤ 10 attempts) under the owner's pin rule. If an attempt is pinned, evaluate G-0023, G-0024 and G-0025 once on SportsMOT val.

**Architecture:**
- `sdb/track.py`:
  - `Track` stores the centre and frame of its last two matched detector boxes (births included);
  - `velocity_step(lk_box, old_box, conf, vel, vel_conf, vel_weight)` blends the centre step;
  - `run_sequence(carrier="lkv")` runs the LK step, then `velocity_step` per track;
  - `parse_lkv_config(path)` validates the config.
  - Carrier "lk" output stays byte-identical.
- `timing` counts per job: `lk_steps` (track LK steps on frames t ≥ 2) and `vel_steps` (steps where the velocity was blended in).
- `sdb/run_schedules.py`: `--tracker lkv` with `--carrier-config`; meta `tracker` "lkv" and `carrier_config_sha256`; the two timing keys summed like `snap_pairs`.
- `sdb/gate_stats.py`: modes `G-0023`, `G-0024`, `G-0025` (`CAND LK`), the same statistics as G-0020, G-0021, G-0022. The dev pin uses `proxy-d11` unchanged (OC-106).
- New scripts `scripts/d12_attempt.sh NN` (from d11_attempt.sh: `--tracker lkv`, no light cache, `D12_RESUME=1`) and `scripts/d12_val.sh CONFIG` (from d11_val.sh: refuses unless research/LEDGER.md has a `## ` line containing "pinned for G-0023" that quotes the config's sha256; writes `results/d12_val_gate.csv`; reuses `results/d10_val_lk.csv`).
- New config `configs/d12_attempt01.json`.

**Tech Stack:** as D10/D11 (Python 3.12, numpy, OpenCV LK, vendored TrackEval).

**Spec:** research/designs/2026-11-16-gated-velocity-lk.md (with research/decisions-log.md OC-104..OC-106). Gates: research/gates/G-0023.toml, G-0024.toml, G-0025.toml.

## Global Constraints

- Data:
  - dev: `data/sportsmot/train`, 45 sequences, sorted directory listing; R50 cache `runs/dets/sportsmot_train`;
  - gate: `data/sportsmot/val`, 45 sequences, second use; R50 cache `runs/dets/sportsmot_val`. No D12 run touches val before the pin Ruling naming G-0023.
- Config `configs/d12_attemptNN.json`: exactly the keys `carrier` ("lkv"), `vel_conf` (0 < x ≤ 1), `vel_weight` (0 < x ≤ 1); unknown or missing keys rejected. Attempt 01: `{"carrier": "lkv", "vel_conf": 0.75, "vel_weight": 0.5}`.
- Velocity (OC-104): v = (c_last − c_prev) / (f_last − f_prev), full-resolution px per frame, from the track's last two matched detector boxes (the birth box counts as matched at its frame); a missed call keeps them; fewer than two: no velocity.
- Step on every frame t ≥ 2, every track (misses included, call frames included, before association): `flow_box` gives the LK box and conf c; d_LK = centre(LK box) − centre(old box) (0 when fewer than 4 points survived, as flow_box then returns the old box). If c < vel_conf and the track has a velocity: new centre = centre(old box) + vel_weight · v + (1 − vel_weight) · d_LK, width and height of the LK box; else the LK box. Track conf = c.
- Dev attempts:
  - lkv stride12, 12 phases, 45 sequences, A/B → `results/d12_dev_attemptNN.csv`;
  - pin check: `gate_stats proxy-d11 results/d10_dev_base.csv results/d12_dev_attemptNN.csv` prints `pin_ok True` last;
  - N = 10; one change of vel_conf or vel_weight per attempt (OC-105);
  - iteration log: `research/designs/2026-11-16-gated-velocity-lk.iterations.md`.
- Gates G-0023 (HOTA, 95% paired bootstrap CI lower bound, seed 20261113, 10,000 resamples, > −1), G-0024 (mean IDSW difference ≤ 0), G-0025 (mean MOTA difference ≥ 0): candidate `results/d12_val_gate.csv` stride12 12-phase means vs `results/d10_val_lk.csv` (sha256 9616dbce1f2ff5ab94ef7a251886851ddf9e46f982e3ee77616f9f4d4de9b8ab) stride8 8-phase means, 45 sequences; ∓1e9 when a sequence misses a phase.
- Every run: ≤ 4 workers, one thread per worker, pinned off WSL vCPU 7 (`taskset -c 0-6,8-11`, OC-103); CSVs and tracker files A == B.

## Review Focus

- Carrier "lk" output is unchanged: the existing LK golden tests pass, and a train sequence's tracker file with `--tracker lk` equals `runs/d10_dev/base_A/stride12_p0/<seq>.txt` byte for byte (smoke).
- A track with fewer than two matched boxes is never blended, even at c = 0 (test: a new track whose LK step fails stays at its LK box).
- A missed call keeps the stored boxes; a matched call shifts them (test: boxes at frames 1, 13 matched, 25 missed → velocity still from 1 and 13; matched at 37 → from 13 and 37, Δf = 24).
- c exactly equal to vel_conf is not blended (strict <) (test).
- With vel_weight 1 and c < vel_conf the centre moves exactly by v and the size equals the LK box's (test); with c ≥ vel_conf the box equals flow_box's output exactly (test).

---

### Task 1: lkv carrier, config, gate modes, scripts

**Files:**
- Modify `sdb/track.py`, `sdb/run_schedules.py`, `sdb/gate_stats.py`.
- Create `scripts/d12_attempt.sh`, `scripts/d12_val.sh`, `configs/d12_attempt01.json`.
- Test `tests/test_track.py`, `tests/test_run_schedules.py`, `tests/test_gate_stats.py`.

**Interfaces:**
- `velocity_step(lk_box: np.ndarray (4,), old_box: np.ndarray (4,), conf: float, vel: np.ndarray (2,) | None, vel_conf: float, vel_weight: float) -> tuple[np.ndarray (4,), bool]`: the new box and whether the velocity was blended in.
- `Track` gains `det_hist: list[tuple[int, np.ndarray (2,)]]` (at most two, (frame, centre)) and a `velocity() -> np.ndarray | None` method.
- `parse_lkv_config(path: Path) -> tuple[dict, str]` (cfg, sha256 of the bytes), as `parse_light_config`.
- `run_sequence(..., carrier="lkv", carrier_cfg=cfg, timing=t)`; `timing["lk_steps"]`, `timing["vel_steps"]` totals; `summarize_timing` copies them.
- `gate_stats` modes `G-0023 CAND LK`, `G-0024 CAND LK`, `G-0025 CAND LK`, value printed last at full precision.

- [ ] Failing tests: the Review Focus lines; config parsing (missing key, unknown key, vel_conf 0, vel_weight 1.5 rejected; attempt 01 valid); G-0023..G-0025 equal G-0020..G-0022 on the same hand-built files and give ∓1e9 when a sequence misses a phase. RED.
- [ ] Implement. Smoke, not a long job: one train sequence, phase 0, `--tracker lkv` with `configs/d12_attempt01.json` (report lk_steps, vel_steps and their ratio), and the same sequence with `--tracker lk` byte-identical to the D10 base tracker file. Report the exact Task 2 command.
- [ ] Full suite PASS; commit.

### Task 2: dev iteration (Orchestrator)
- [ ] `taskset -c 0-6,8-11 scripts/d12_attempt.sh NN`, A/B (long job). Log in the iteration log: the five proxy statistics and pin_ok; the vel_steps share; HOTA, DetA, AssA, IDSW and MOTA against LK stride 8 and stride 12.
- [ ] Next attempt: one change of vel_conf or vel_weight (OC-105), as the log suggests.
- [ ] Stop at the first pin_ok True (pin Ruling naming G-0023, G-0024, G-0025, quoting the config sha256), or at N = 10 (`Direction-closed` negative).

### Task 3: val gates (Orchestrator)
- [ ] After the pin Ruling: `taskset -c 0-6,8-11 scripts/d12_val.sh configs/d12_attemptNN.json`.
- [ ] Evaluate G-0023, G-0024 and G-0025 once each, with a blind recompute.
- [ ] Results-critique, claim audit, the outcome note, and `Direction-closed`.
