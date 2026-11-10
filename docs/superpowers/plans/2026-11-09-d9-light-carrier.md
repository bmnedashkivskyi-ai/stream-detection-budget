# D9 Light-Detector Carrier Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution mode:** subagent-driven-development for Task 1 (code). Tasks 2–4 are done by the Orchestrator: light caches, dev attempts and val are long jobs; then the gate evaluation and the results text.

**Step 4 answers (research-cycle):** the plan evaluates a gate (G-0017), runs long jobs, has 4 tasks and changes results text, so it is not lite mode. Long jobs follow research-orchestrator:long-job (T_safe from research/config.toml). There are no parallel variants: attempts run one at a time.

**Goal:** Cache MobileNetV3-Large-FPN Faster R-CNN person detections for the 20 train1 sequences. Between the expensive detector's stride-12 calls, snap tracks to light boxes. Iterate on dev (≤ 10 attempts) against LK stride 8. If an attempt meets the dev proxy, evaluate G-0017 once on DanceTrack val.

**Architecture:**
- `sdb/detect.py` gains `--model {resnet50_fpn_v2, mobilenet_v3_large_fpn, mobilenet_v3_large_320_fpn}`. The default is unchanged, so its output stays byte-identical.
- `sdb/track.py` gains `snap_boxes` and `run_sequence(..., carrier="light", light_dets=..., carrier_cfg=...)`. LK output stays byte-identical.
- `sdb/run_schedules.py` gains `--tracker light --light-dets DIR --carrier-config JSON`. The carrier sha goes into the meta, as for raft.
- `sdb/gate_stats.py` gains the mode `G-0017 D9CSV D7CSV`. The proxy reuses `proxy-d8`.
- New scripts: `scripts/d9_light.sh SPLIT SEQ…`, `scripts/d9_attempt.sh NN`, `configs/d9_attempt01.json`.

**Tech Stack:** as before; torchvision `fasterrcnn_mobilenet_v3_large_fpn` with `FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1`. Weights are downloaded once to the torch hub cache, and their sha256 goes into data_manifest.

**Spec:** research/designs/2026-11-09-light-detector-carrier.md. Gate: research/gates/G-0017.toml.

## Global Constraints

- Dev: all 20 train1 sequences, expensive detections `runs/dets/train1`, base `results/d8_dev_base.csv` (LK stride8 + stride12, A == B). Val gets no light cache and no runs until an attempt meets the proxy and its pin Ruling naming G-0017 is committed.
- Light cache: `sdb/detect.py --model mobilenet_v3_large_fpn`, COCO_V1 weights, person label 1, MIN_SCORE 0.05, the weights' own transforms, batch 1, CUDA. Output `runs/dets_light/<split>/<seq>.npz`, same keys as the R50 cache, plus the key `model`. Computed twice (B in `runs/dets_light/<split>_check/`) and compared with `sdb.compare_dets` (box 0.01 px, score 1e-4). On a mismatch, rerun with deterministic algorithms; if it still differs, stop and go to the owner (OC-084).
- Carrier config JSON keys: `carrier` ("light"), `light_model` (must equal the cache's `model`), `light_score` (0 ≤ x ≤ 1), `snap_iou` (0 < x ≤ 1), `snap` ("replace" | "blend"). Unknown or missing keys are rejected. Attempt 01: light, mobilenet_v3_large_fpn, 0.5, 0.5, replace.
- Light step: only at frames t ≥ 2 that are not calls, after the LK step for every track. Light boxes of frame t with score ≥ light_score are matched to all tracks (misses > 0 included) by Hungarian IoU (`match` with thr = snap_iou). A matched box becomes the light box ("replace") or the mean of the LK and light boxes ("blend"). Misses, births, removal and reporting are unchanged. At call frames the light detector is not used.
- Runner: `--tracker light` needs `--light-dets` and `--carrier-config`. It checks before any job that each light cache's `n_frames` equals the frame count and its `model` equals `light_model`. Stride schedules are supported. `--tracker lk` is unchanged.
- Attempt: light stride12 (12 phases), 20 sequences, A/B, ≤ 4 workers, 1 thread per worker → `results/d9_dev_attemptNN.csv`. Proxy: `gate_stats proxy-d8 results/d8_dev_base.csv results/d9_dev_attemptNN.csv` > −1. N = 10. Iteration log: `research/designs/2026-11-09-light-detector-carrier.iterations.md`.
- Compute report (OC-087): mean `ms_per_frame` excluding frame 1, light cache and R50 cache, same split.

## Review Focus

- A light box overlapping two tracks goes to one track only (Hungarian), and the other track keeps its LK box (test).
- `run_sequence(carrier="light")` with a light cache whose frame count differs raises before tracking (test).
- At a call frame, a light box that differs from the call's detection has no effect on the output (test: the same output with and without light boxes on call frames).
- Light boxes never create tracks: a light box far from any track adds no row (test).
- `G-0017` on hand-built files equals the formula; it is −1e9 when file (1) misses a phase or file (2) misses a sequence; other schedules are ignored (test, mirroring the G-0016 tests).

---

### Task 1: light cache option, snap step, runner, G-0017 mode, scripts

**Files:** Modify `sdb/detect.py`, `sdb/track.py`, `sdb/run_schedules.py`, `sdb/gate_stats.py`. Create `scripts/d9_light.sh`, `scripts/d9_attempt.sh`, `configs/d9_attempt01.json`. Test `tests/test_detect.py` (model choice, no GPU: the builder function only), `tests/test_track.py`, `tests/test_run_schedules.py`, `tests/test_gate_stats.py`.

**Interfaces:**
- `parse_light_config(path: Path) -> tuple[dict, str]` (cfg, sha256 of the bytes), in `sdb/track.py` next to `parse_carrier_config`.
- `snap_boxes(track_boxes: np.ndarray (N,4), light_boxes: np.ndarray (M,4), snap_iou: float, snap: str) -> np.ndarray (N,4)` in `sdb/track.py`.
- `run_sequence(frame_files, dets, schedule, signal=None, timing=None, carrier="lk", flow=None, carrier_cfg=None, light_dets=None)`, where `light_dets` is a dict like `dets` (boxes, scores, frame, n_frames).
- `scripts/d9_light.sh SPLIT SEQ…` writes A, B and compares. `scripts/d9_attempt.sh NN` is modelled on `scripts/d8_attempt.sh`: meta tracker "light", `carrier_config_sha256`, the same dets_sha256 as the base, 240 rows, `ab_check.sh`, proxy.

- [ ] Failing tests for the Review Focus lines, config parsing (unknown key, model mismatch), `snap_boxes` (no light boxes → unchanged; IoU below snap_iou → unchanged; replace; blend = mean), and the LK golden test; RED.
- [ ] Implement. Smoke: light cache for dancetrack0001 `--limit 40` twice into `runs/scratch/`, compare, report ms per frame and GPU memory; then `run_sequence(carrier="light")` on those 40 frames in a short script; stop. No long job in this task.
- [ ] Full suite PASS; commit.

### Task 2: light caches (Orchestrator, long job)
- [ ] `scripts/d9_light.sh train1 <20 seqs>` (A, B, compare); record weights sha256, cache sha256 and the mean ms per frame (frame 1 excluded) in data_manifest; commit.

### Task 3: dev iteration (Orchestrator)
- [ ] Attempts with `scripts/d9_attempt.sh NN`. Each attempt logs DetA, AssA and IDSW against LK stride 12, the share of tracks snapped (diagnostic script), and the reason for the next change.

### Task 4: val gate (Orchestrator)
- [ ] After the pin Ruling: `scripts/d9_light.sh val <25 seqs>`. Run `run_schedules --tracker light --schedules stride12` on val twice, A == B → `results/d9_val_gate.csv`. Evaluate G-0017 once with a blind recompute. Then results-critique, claim audit and the outcome note.
