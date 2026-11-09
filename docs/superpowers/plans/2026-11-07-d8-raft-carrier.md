# D8 RAFT-small Carrier Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution mode:** subagent-driven-development for Task 1 (code); Tasks 2–4 by the Orchestrator (flow caches, dev base and attempts, val are long jobs; gate evaluation; results text).

**Goal:** Cache RAFT-small flow for the 20 train1 sequences, track with a dense-flow box step at fixed stride 12, iterate on the 20 dev sequences (≤ 10 attempts) against LK stride 8, and, if an attempt meets the dev proxy, evaluate G-0016 once on DanceTrack val.

**Architecture:** New `sdb/flow.py` (RAFT-small flow cache per sequence + compare CLI + per-frame timing). `sdb/track.py` gains `flow_box_dense` and `run_sequence(..., carrier="lk" | "raft", flow=None, carrier_cfg=None)`; LK output byte-identical. `sdb/run_schedules.py` gains `--tracker raft --flow-cache DIR --carrier-config JSON` (carrier sha in meta as `carrier_config_sha256`). `sdb/gate_stats.py` gains modes `G-0016 D8CSV D7CSV` and `proxy-d8 BASE ATTEMPT` (the same CI statistic on dev, seed 20261107, any sequence count ≥ 1; prints the value last). Scripts `scripts/d8_flow.sh SPLIT SEQS…`, `scripts/d8_base.sh`, `scripts/d8_attempt.sh NN`.

**Tech Stack:** as before; torchvision `raft_small` with `Raft_Small_Weights.C_T_V2` (weights downloaded once to the torch hub cache; sha256 recorded in data_manifest).

**Spec:** research/designs/2026-11-07-raft-carrier.md. Gate: research/gates/G-0016.toml.

## Global Constraints

- Dev: all 20 train1 sequences, detections `runs/dets/train1`. Val untouched (no flow, no runs) before an attempt meets the proxy and its pin Ruling naming G-0016 is committed.
- Flow: frames t−1 → t, RGB at scale `flow_scale` (0.5 → 640×360), weights' own transforms, `num_flow_updates` (12), CUDA fp32, `torch.use_deterministic_algorithms(True)` and cudnn deterministic, `torch.no_grad()`. Cache file `runs/flow/<split>/s<scale>_u<updates>/<seq>.npy`, float16, shape (n − 1, 2, H, W) at that scale (index t−2 holds flow into frame t), plus `<seq>.timing.json` (ms per frame pair, GPU-synchronised). Compare CLI: max |A − B| over all values ≤ 0.01 (pixels at the flow scale) per sequence, else exit 1.
- Box step `flow_box_dense(flow_t, box, s, inner, scale_est, agg)`: the 8×8 grid of `flow_box` on the inner `inner` fraction (0.8) of the box at scale s; flow sampled bilinearly (border clamp); displacement = median (`agg="median"`) or 20%-trimmed mean (`agg="trimmed"`) of the samples; if `scale_est`, scale = median pairwise-distance ratio clipped to [0.8, 1.25] exactly as `flow_box`, else 1.0; boxes under 2 px at scale s stay put; returns (box, 1.0, empty fb array).
- Carrier config JSON keys: `carrier` ("raft"), `flow_scale` (0.5 or 1.0), `num_flow_updates` (int ≥ 1), `inner` (0 < x ≤ 1), `scale_est` (bool), `agg` ("median" | "trimmed"); unknown keys rejected. Attempt 1: raft, 0.5, 12, 0.8, true, median.
- Runner: `--tracker raft` needs `--flow-cache` (the dir for the config's scale/updates) and `--carrier-config`; checks each sequence's cache shape against its frame count before any job; schedules every/stride8/stride12/stride16 supported; `--tracker lk` unchanged.
- Dev base `results/d8_dev_base.csv`: LK stride8 + stride12, 20 sequences, A/B. Attempt: RAFT stride12 (12 phases), 20 sequences, A/B, ≤ 4 workers, 1 thread per worker → `results/d8_dev_attemptNN.csv`; proxy `gate_stats proxy-d8 results/d8_dev_base.csv results/d8_dev_attemptNN.csv` (base stride8 rows vs attempt stride12 rows) > −1.
- Iteration log `research/designs/2026-11-07-raft-carrier.iterations.md`; N = 10.

## Review Focus

- Zero flow: `flow_box_dense` returns the input box unchanged (scale 1) (test).
- Uniform flow (dx, dy) at scale 0.5: box moves by (2dx, 2dy) in full-resolution pixels (test).
- `run_sequence(carrier="lk")` byte-identical to before (golden test); `carrier="raft"` with a cache of the wrong length raises before tracking (test).
- `G-0016` on hand-built files: equals the formula; −1e9 when file (1) misses a phase or file (2) a sequence; other schedules ignored (test).
- Flow compare CLI: identical arrays pass; one value off by 0.02 fails (test, synthetic arrays).

---

### Task 1: flow cache, dense box step, runner, gate modes, scripts

**Files:** Create `sdb/flow.py`, `scripts/d8_flow.sh`, `scripts/d8_base.sh`, `scripts/d8_attempt.sh`, `configs/d8_attempt01.json`; Modify `sdb/track.py`, `sdb/run_schedules.py`, `sdb/gate_stats.py`; Test `tests/test_flow.py`, `tests/test_track.py`, `tests/test_run_schedules.py`, `tests/test_gate_stats.py`.

- [ ] Failing tests for the Review Focus lines and config parsing; RED.
- [ ] Implement. Smoke: flow cache for dancetrack0001 frames 1..40 only (a `--limit` option) twice into `runs/scratch/`, compare, report ms per pair and GPU memory; then `run_schedules --tracker raft --schedules stride12` on that 40-frame clip is not possible with partial caches, so instead run `run_sequence` directly on the 40 frames in a short script; stop.
- [ ] Full suite PASS; commit.

### Task 2: flow caches and dev base (Orchestrator, long jobs)
- [ ] `scripts/d8_flow.sh train1 <20 seqs>` (A, B, compare); record cache sha256 and mean ms per pair in data_manifest; `scripts/d8_base.sh`; commit.

### Task 3: dev iteration (Orchestrator)
- [ ] Attempts as before with `scripts/d8_attempt.sh NN`; per attempt DetA/AssA against LK stride 8 (exploratory).

### Task 4: val gate (Orchestrator)
- [ ] After the pin Ruling: `scripts/d8_flow.sh val <25 seqs>`; `run_schedules --tracker raft --schedules stride12` on val twice, A == B → `results/d8_val_gate.csv`; evaluate G-0016 once with blind recompute; results-critique, claim audit, outcome note.
