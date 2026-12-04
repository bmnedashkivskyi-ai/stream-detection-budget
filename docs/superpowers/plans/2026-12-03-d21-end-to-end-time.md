# D21 Live End-to-End Time per Frame (DanceTrack train2 frames) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution mode:** subagent-driven-development for Tasks 1–2 (code, harness check). Tasks 3–4 are done by the Orchestrator (the timing run is a long job; then the gate evaluation and the results text).

**Step 4 answers (research-cycle):** the plan evaluates a gate (G-0049); it runs a long job (research-orchestrator:long-job); it has 4 tasks; it changes results text. Not lite mode. No parallel variants.

**Goal:** `sdb/e2e_time.py`, gate mode G-0049 and `scripts/d21_e2e.sh`; check the harness on 2 train1 dev sequences; time D10 at stride 12 and LK at stride 8 (and the report arms) on DanceTrack train2 frames once; evaluate G-0049 once.

**Architecture:** a new module times, per (sequence, arm), a live detector stage (GPU) and the unchanged `run_sequence` (CPU) on the cached dets, checks the work against the D20 outputs and the caches, and writes one CSV row per (sequence, arm, repeat). `sdb/gate_stats.py` gets mode G-0049. A bash script guards and runs it.

**Tech Stack:** as D20 (torch/torchvision CUDA, OpenCV, numpy, pytest).

**Spec:** research/designs/2026-12-03-d21-end-to-end-time.md (OC-158..OC-164). Gate: research/gates/G-0049.toml.

## Global Constraints

- Gate data: the frames of DanceTrack train2 (`data/dancetrack/train2`). Implementers never time anything on train2 and never read its gt; the harness check uses train1 dev sequences dancetrack0006 and dancetrack0008 with `runs/dets/train1` and `runs/dets_light/train1`, outputs under `runs/scratch/`.
- `sdb/track.py`, `sdb/detect.py`, `sdb/run_schedules.py` are not changed. Use `detect.load_model`, `detect.enable_deterministic`, `detect.COCO_PERSON`, `track.run_sequence`, `track.stride_schedule`, `track.write_mot`, and the light-config parser that `sdb/run_schedules.py` uses for `--tracker light`.
- Arms (exact names): `d10_s12` = carrier "light", configs/d10_attempt01.json, stride 12; `lk_s8`, `lk_s4`, `lk_s12`, `lk_s1` = carrier "lk", stride 8, 4, 12, 1. Phase 0 only: call frames t with (t − 1) % k == 0. D10's light frames: non-call frames t ≥ 2.
- Repeats and order (OC-159): per sequence (sorted), read every frame file's bytes once (untimed); for r in 1, 2, 3: r odd → d10_s12 then lk_s8, r even → lk_s8 then d10_s12; then lk_s4, lk_s12, lk_s1 with repeat 1. One untimed warm-up before the first sequence: 20 frames of each detector, one `run_sequence` on the first 50 frames.
- Timing (OC-158): `time.perf_counter`; detector stage per frame: read file, `decode_jpeg(..., device)`, `torch.cuda.synchronize()` (decode time ends), `model([transform(img)])[0]`, person filter, `.cpu()`, `torch.cuda.synchronize()` (forward time ends); det_ms = sum of forward times, decode_ms = sum of read+decode times; track_ms = wall time of the whole `run_sequence` call. e2e_ms_per_frame = (decode_ms + det_ms + track_ms) / frames.
- Checks (OC-161), each failure raises and stops with a non-zero exit and no row for that sequence: (a) the MOT text of each repeat of d10_s12 and lk_s8 equals byte for byte the reference file (`--ref-d10 DIR/<seq>.txt`, `--ref-lk8 DIR/<seq>.txt`; without a ref dir, a fresh `run_sequence` on the same input written by `write_mot`); (b) first repeat of each gated arm: per detector frame, same box count, max |Δbox| ≤ 0.01, max |Δscore| ≤ 1e-4 against the cache (`sdb.compare_dets.BOX_TOL`, `SCORE_TOL`); (c) calls returned by `run_sequence` and the detector stage's call count both equal the schedule's, and light frames equal the count of non-call t ≥ 2.
- Raw file: `results/d21_e2e_time.csv`, header exactly `seq,arm,repeat,frames,calls,light_frames,decode_ms,det_ms,track_ms,e2e_ms_per_frame`, floats written with `repr`; rewritten atomically (tmp + replace) after each completed sequence; `--resume` keeps the sequences already complete in the file and skips them. `<out>.meta.json`: git commit and dirty flag, GPU name, torch/torchvision/OpenCV versions, sha256 of each cache file used and of the carrier config, argv, start/end times, resumed (bool).
- Process (OC-160): one process, `taskset -c 0-6,8-11`, default thread settings, `enable_deterministic()`.
- G-0049 exactly as research/gates/G-0049.toml `metric` (seed 20261203, 97.5th percentile, sentinel +1e9).
- Commit messages carry no co-author trailer.

## Review Focus

- A gated repeat whose tracker output differs from the reference by one byte stops the run (no row written for that sequence; earlier complete sequences stay in the CSV).
- `--resume` after a crash mid-sequence: complete sequences kept unchanged, the partial sequence redone from repeat 1, `resumed` true in the meta.
- `--limit N` (smoke only): caches truncated to frames 1..N (boxes, scores, frame filtered; n_frames = N; ms_per_frame sliced) so `run_sequence`'s frame-count checks pass; refused together with `--ref-d10`/`--ref-lk8`.
- G-0049 on hand-built CSVs equals a direct numpy computation; sentinel on 19 or 21 sequences, a different sequence set, 2 or 4 repeats of a gated arm; extra arms ignored.
- Existing gate modes unchanged (full test suite passes).

---

### Task 1: harness module and gate mode

**Files:** create `sdb/e2e_time.py`, `tests/test_e2e_time.py`; modify `sdb/gate_stats.py`, `tests/test_gate_stats.py`.

**Interfaces (produces):**
- `ARMS: dict[str, tuple[str, int]]` = {"d10_s12": ("light", 12), "lk_s8": ("lk", 8), "lk_s4": ("lk", 4), "lk_s12": ("lk", 12), "lk_s1": ("lk", 1)}
- `detector_plan(n_frames: int, carrier: str, k: int) -> list[tuple[int, str]]` — (t, "heavy"|"light") in frame order.
- `detector_stage(frame_files, plan, models: dict[str, tuple[model, transform]], device) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], float, float]` — boxes/scores per frame, decode_ms, det_ms.
- `truncate_cache(d: dict, n: int) -> dict`
- `check_live(live, cache: dict, frames) -> None` (raises `CheckError`)
- `time_arm(frame_files, arm, dets, light_dets, carrier_cfg, models, device, ref_path: Path | None, check_boxes: bool) -> dict` — the CSV row fields except seq/repeat.
- `main(argv) -> int`, CLI: `--data DIR --seqs ... --dets DIR --light-dets DIR --carrier-config PATH --out CSV [--ref-d10 DIR --ref-lk8 DIR] [--limit N] [--resume] [--device cuda]`.
- gate_stats: `SEED_D21 = 20261203`, `D21_SEQS` (the 20 names of G-0049, sorted), mode `G-0049 CSV`.

- [ ] Failing tests first (RED shown), CPU only, with stub models (a callable returning fixed person and non-person boxes) and tiny synthetic JPEG sequences in tmp_path: `detector_plan` counts for (light, 12) and (lk, 8) on 25 frames (calls 3 / 4, light 21 / 0); `truncate_cache`; `check_live` pass and each failure (count, box 0.02, score 2e-4); row fields and e2e arithmetic with a monkeypatched clock; the order of arms per repeat; Review Focus lines 1–3; G-0049 Review Focus line 4.
- [ ] Implement; tests green; `.venv/bin/python -m pytest -q` all pass.
- [ ] Commit.

### Task 2: run script and harness check

**Files:** create `scripts/d21_e2e.sh`, `tests/test_d21_scripts.py`.

- [ ] `scripts/d21_e2e.sh`: with `D21_SMOKE=1`: data `data/dancetrack/train1`, seqs dancetrack0006 dancetrack0008, caches runs/dets/train1 and runs/dets_light/train1, `--limit 200`, out `runs/scratch/d21_smoke.csv`, no guard. Otherwise: refuses unless research/LEDGER.md has a `Gate-committed · G-0049` heading and `sdb/` and `configs/` are clean; data `data/dancetrack/train2` (20 sequences, sorted); manifest check of runs/dets/train2 and runs/dets_light/train2 as scripts/d20_train2.sh; refs `runs/d20_train2/d10_A/stride12_p0` and `runs/d20_train2/lk8_A/stride8_p0`, each must hold 20 files; out `results/d21_e2e_time.csv`; `D21_RESUME=1` passes `--resume`; afterwards checks 20 × (3 + 3 + 3) = 180 data rows and prints `sha256sum` of the CSV. `taskset -c 0-6,8-11 .venv/bin/python -X faulthandler -m sdb.e2e_time`. No other override variable.
- [ ] Static tests of the script (guard literal, manifest check before the run, refs, row count 180, the only variables `D21_SMOKE`, `D21_RESUME`).
- [ ] Harness check: run `D21_SMOKE=1 scripts/d21_e2e.sh` once (GPU, about a minute); report exit status, the row count (2 × 9 = 18) and that checks (a)–(c) passed. Report no timing value.
- [ ] Commit; report the exact gate-run command.

### Task 3 (Orchestrator): gate run

- [ ] `gate_check.py check`; then `scripts/d21_e2e.sh` in the background (long-job), one notification; done = exit 0, 180 rows, meta present.
- [ ] Commit results/d21_e2e_time.csv and its meta; record CSV sha256 in data_manifest/README.md is not needed (tracked file).

### Task 4 (Orchestrator): evaluation and results

- [ ] Recompute command file, blind recompute (metric text + raw file only), `gate_check.py evaluate`, `check --recompute`, Gate-evaluated entry.
- [ ] OC-164 diagnostic (research/diagnostics/d21_reported_times.py and output), results critique, outcome note, claim audit, final review, Direction-closed, Concept-review.
