# D23 RT-DETR Pipeline (threshold pin on train1, gates on DanceTrack train2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution mode:** subagent-driven-development for Tasks 1–2 (code). Tasks 3–4 by the Orchestrator (GPU caches and tracker runs are long jobs under research-orchestrator:long-job; the threshold sweep is the practice-6 run; then the pin Ruling, gate commits, gate run and evaluation).

**Step 4 answers (research-cycle):** the plan evaluates gates (G-0050..G-0052, committed after the pin per ADR-0029); it runs long jobs; it has 4 tasks; it changes results text. Not lite mode. Parallel variants: the 5-threshold sweep (practice 6, Ledger 2026-12-08 · Ruling · Practice 6 adopted for the Goal 17 score-threshold sweep only).

**Goal:** Add RT-DETR R50 to the detection cache, a tracker score threshold option, the dev sweep and pin tooling, gate modes G-0050..G-0052 and the train1/train2 run scripts.

**Architecture:**
- `sdb/detect.py`: model `rtdetr_r50vd` via transformers (pinned version and weights revision).
- `sdb/track.py` / `sdb/run_schedules.py`: `det_score` parameter (default `DET_SCORE`), recorded in meta and fingerprint.
- `sdb/gate_stats.py`: modes `pin-d23` (sweep selection) and `G-0050`, `G-0051`, `G-0052`.
- `scripts/d23_dev.sh` (train1 caches A/B + sweep A/B), `scripts/d23_train2.sh` (guarded on the three Gate-committed headings: train2 caches A/B, runs A/B).

**Tech Stack:** torch 2.5.1+cu124, transformers (pinned), numpy, OpenCV, vendored TrackEval, pytest.

**Spec:** research/designs/2026-12-08-d23-rtdetr-pipeline.md (OC-169..OC-172). Goal: research/goal-17-rtdetr-pipeline.md.

## Global Constraints

- Weights: `PekingU/rtdetr_r50vd` at revision `df939e661d8c52e80608d1ec566561aabd25a4e7`, loaded with `RTDetrForObjectDetection` and `RTDetrImageProcessor` from transformers `4.47.1` (added to requirements.txt; if 4.47.1 cannot load the checkpoint with torch 2.5.1, the implementer reports NEEDS_CONTEXT, no other version is picked silently). Person = the checkpoint config's `id2label` key whose value is `"person"`, looked up, not hard-coded.
- RT-DETR inference: fp32, `torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`; `--deterministic` as the existing flag; post-processing with `threshold=MIN_SCORE` (0.05) and `target_sizes` = the original (height, width); boxes x1, y1, x2, y2 float32 full resolution; npz format unchanged with `model = "rtdetr_r50vd"`.
- Existing caches and existing run outputs stay byte-identical (default model and default det_score 0.5); full test suite passes.
- Dev = the 20 sequences of `data/dancetrack/train1`; gate = the 20 of `data/dancetrack/train2`. Implementers produce nothing on train2 (no cache, no run, not even a smoke) and read no metric on train1.
- Sweep thresholds exactly `0.3 0.4 0.5 0.6 0.7`; pin = highest mean per-sequence HOTA of schedule `every`, ties to the lower threshold.
- Gates (seed 20261208, 10,000 bootstrap draws, `rng.integers` resampling over sequences in name order, 2.5th percentile): G-0050 = CI lower of HOTA d, d = 12-phase-mean D10 `stride12` − 8-phase-mean LK `stride8`; G-0051 = mean IDSW d of the same arms; G-0052 = CI lower of HOTA d, d = 8-phase-mean LK `stride8` − 12-phase-mean LK `stride12` (both from the LK file). Sentinels −1e9 (G-0050, G-0052) / +1e9 (G-0051) on: a sequence set other than the 20 train2 names (constant `D23_SEQS`), wrong phase counts, a meta `det_score` other than the pinned value passed to the mode (`--det-score`), or a meta dets sha256 set other than the train2 RT-DETR manifest lines.
- Every run: ≤ 4 workers, `taskset -c 0-6,8-11`, one pass at a time, A == B (caches: `sdb.compare_dets`; CSVs and run dirs: `scripts/ab_check.sh`), resume variable per script.
- Commit messages carry no co-author trailer.

## Review Focus

- RT-DETR person id taken from the wrong label space (torchvision's 1 vs the checkpoint's id): test with a fake config whose person id is not 1.
- `det_score` default path byte-identical: golden test on the existing synthetic dataset with and without `--det-score 0.5`.
- Resume after changing `--det-score` must refuse (fingerprint): test.
- Gate modes on a CSV made at another threshold or on train1 caches: sentinel, tested.
- `d23_train2.sh` produces nothing (no cache) unless the three `Gate-committed · G-0050/51/52` headings exist: static test and a dry run with a temp Ledger copy.

---

### Task 1: RT-DETR detector and the det_score option

**Files:** modify `sdb/detect.py`, `sdb/track.py` (only the `det_score` parameter), `sdb/run_schedules.py`, `requirements.txt`; tests in `tests/test_detect.py`, `tests/test_track.py`, `tests/test_run_schedules.py`.

**Interfaces:**
- Produces: `sdb.detect --model rtdetr_r50vd`; `run_sequence(..., det_score: float = DET_SCORE)`; `run_schedules --det-score FLOAT` (meta key `det_score`, always written, = 0.5 by default; in the fingerprint).

- [ ] Failing tests: RT-DETR path with a tiny random-init `RTDetrForObjectDetection` from a config (no download) on 2 synthetic frames: npz keys and dtypes, `model` key, person filter by `id2label` (person id ≠ 1), scores ≥ 0.05, boxes inside the frame; `det_score` 0.5 byte-identical rows on the synthetic dataset; `det_score` 0.95 drops detections (fewer tracks); `--det-score` in meta and fingerprint, resume refuses a different value.
- [ ] Install `transformers==4.47.1` in .venv (pip), add to requirements.txt; implement; full suite passes.
- [ ] One real-weights smoke: `sdb.detect --model rtdetr_r50vd --deterministic --data data/dancetrack/train1 --seqs dancetrack0027 --limit 5 --out runs/scratch/d23_smoke` twice and `sdb.compare_dets` A vs B; report the downloaded revision, `model.safetensors` sha256, peak GPU memory (`torch.cuda.max_memory_allocated`) and ms per frame; read no metric.
- [ ] Commit.

### Task 2: sweep, pin and gate modes; run scripts

**Files:** modify `sdb/gate_stats.py`; create `scripts/d23_dev.sh`, `scripts/d23_train2.sh`; tests `tests/test_gate_stats.py`, `tests/test_d23_scripts.py`.

**Interfaces:**
- Consumes: Task 1's `--model rtdetr_r50vd`, `--det-score`, meta `det_score`.
- Produces:
  - `gate_stats pin-d23 CSV_0.3 CSV_0.4 CSV_0.5 CSV_0.6 CSV_0.7`: prints one line per threshold `det_score=<t> mean_hota=<repr>` and last `pin=<t>`; each CSV must hold schedule `every` for exactly the 20 train1 sequences and its meta `det_score` must equal its position's threshold, else exit 2.
  - `gate_stats G-0050|G-0051 CAND BASE --det-score T`, `gate_stats G-0052 LKFILE --det-score T` as in Global Constraints.
  - `scripts/d23_dev.sh`: guard `Direction-opened · D23:` in the Ledger and clean `sdb/`, `configs/`; RT-DETR train1 caches A (`runs/dets_rtdetr/train1`) and B (`runs/dets_rtdetr/train1_check`) with `--deterministic`, `compare_dets` (exit on mismatch), then prints sha256sum lines of the A files; then for each threshold LK `--schedules every --det-score T` A and B → `results/d23_dev_every_t<T>.csv` (20 rows each), `ab_check.sh`. `D23_RESUME=1`; `D23_SMOKE=1` (sequences dancetrack0027 and dancetrack0016, `--limit 50`, outputs under `runs/scratch/d23_smoke`).
  - `scripts/d23_train2.sh`: refuses (exit 5) unless the Ledger has `Gate-committed · G-0050`, `· G-0051`, `· G-0052` headings and `PIN` env var equals the pinned threshold written in `research/gates/G-0050.toml` (key `det_score` in its metric text or params, as the gate file defines); then train2 RT-DETR caches A/B (`runs/dets_rtdetr/train2`, `_check`), compare_dets, sha256 lines; then, all with `--det-score $PIN` and `--dets runs/dets_rtdetr/train2`: LK `every stride4 stride8 stride12 stride16` → `results/d23_train2_lk.csv` (20 × 41 = 820 rows), D10 (`--tracker light --light-dets runs/dets_light/train2 --carrier-config configs/d10_attempt01.json --schedules stride12`) → `results/d23_train2_d10.csv` (240 rows), each A then B with `ab_check.sh`; light cache sha256 checked against data_manifest before any run. `D23_RESUME=1`. No metric printed.
- [ ] Failing tests (hand-built CSVs and metas; static script tests as tests/test_d20_scripts.py); implement; full suite; smoke `D23_SMOKE=1 scripts/d23_dev.sh` once (exit 0, wall time only, no metric read).
- [ ] Commit.

### Task 3 (Orchestrator): dev caches, sweep, pin, gates

- [ ] Long-job smoke with peak memory (GPU and RSS); then `scripts/d23_dev.sh` in the background; done = exit 0, row counts, A == B; sha256 lines into data_manifest/README.md (with the weights revision, safetensors sha256, transformers version, licence).
- [ ] `gate_stats pin-d23 …`; pin `Ruling` (all five values, best of 5, edge/flat noted per OC-170).
- [ ] Gate files G-0050..G-0052 with the pinned threshold; `gate_check.py record`; Gate-committed entries (research-gate).

### Task 4 (Orchestrator): gate run and evaluation

- [ ] `PIN=<t> scripts/d23_train2.sh` in the background under long-job; done = exit 0, rows 820 and 240, A == B; sha256 lines committed.
- [ ] Evaluate each gate once with `gate_check.py check`; separate-agent recomputation; `[result]`; results-critique; outcome note; claim-audit; Direction-closed, Goal-closed.
