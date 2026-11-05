# D3 LK Carrier + Appearance-Consistency Trigger Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution mode:** subagent-driven-development for Task 1 (code); Tasks 2–3 are run by the Orchestrator (research-cycle step 4: evaluates gates — yes; long jobs — yes; text stating results — yes; not lite mode). Orchestrator call under delegation (decisions-log OC-022).

**Goal:** Attach the D2 appearance embedding to the unchanged LK tracker as a schedule input, iterate the budgeted trigger on it on 5 train dev sequences (≤ 10 attempts), and, if an attempt meets the dev proxy, evaluate G-0007..G-0009 once on DanceTrack val.

**Architecture:** `sdb/track.run_sequence` gains an optional `signal` (D2's on_frame/on_match protocol) that only feeds `FrameState.track_confs`. `sdb/appearance.AppSignal` is `AppUncSignal` without the uncertainty factor. Trigger rule `frac_low_conf_app` selects LK + `AppSignal` in `sdb/run_schedules.py` and `sdb/calibrate_tau.py`. `scripts/d3_attempt.sh` runs an attempt twice against `results/d1_dev_base.csv`.

**Tech Stack:** as D2 (Python 3.12 `.venv`, torch 2.5.1/torchvision 0.20.1 cu124, OpenCV 4.10, numpy 1.26.4, scipy 1.14.1, TrackEval 12c8791, pytest 8.3.3).

**Spec:** research/designs/2026-11-05-lk-appearance-trigger.md. Gates: research/gates/G-0007.toml, G-0008.toml, G-0009.toml.

## Global Constraints

- Val is not downloaded, read or scored before an attempt meets the dev proxy and its pin `Ruling` naming G-0007..G-0009 is committed.
- Dev: train1 dancetrack0006, 0008, 0012, 0032, 0051; detections `runs/dets/train1`; dev base `results/d1_dev_base.csv` (not re-run).
- LK tracker constants and behaviour unchanged (DET_SCORE 0.5, IOU_MATCH 0.3, MAX_MISSES 2, GRID 8, FB_MAX 1.0, FLOW_SCALE 0.5, MIN_POINTS 4). With `signal=None`, `run_sequence` output is byte-identical to the code at 07d2d8b.
- Signal hook order in `run_sequence`: frame t ≥ 2: flow step → `confs = signal.on_frame(t, path, reported)` (reported = `misses == 0`, same order as `track_confs`) → schedule decides; after a detector call: `signal.on_match(t, path, pairs)` with (track, detection xyxy box) for each matched and each new track, skipped when there are no pairs. Frame 1: no on_frame; on_match after its call. The signal never changes boxes, IDs or association; LK `Track.conf` keeps its point-survival meaning in rows.
- `AppSignal`: conf = app = cos(e_now, e_ref), e_now from the track's current box, e_ref from the detection box at its last match; 0.0 if no reference or either embedding is zero. Embedder, crop, determinism flags, timing (t, decode_ms, embed_ms, n_boxes) exactly as `AppUncSignal`.
- Trigger rule `frac_low_conf_app`: keys `tau, phi, c_max, budget, min_gap, embed_model ("resnet18_imagenet1k_v1"), embed_device ("cuda"|"cpu")`; `budget` must be 16; requires `--tracker lk`; D1 (`frac_low_conf`) and D2 (`frac_low_conf_app_unc`) configs parse as before.
- Attempt 1: C_max 4, φ 0.25, min_gap 0, τ = 20th percentile (numpy default) of `conf` of reported tracks, frames ≥ 2, phase-0 stride 16, LK + AppSignal, 5 dev sequences.
- Budget: calls ≤ 1 + floor((n − 1)/16) on every sequence.
- Dev proxy: mean T ≥ mean E − 5 and (mean T − mean S)/mean S ≥ 0.05 (per-sequence HOTA means, E and S from `results/d1_dev_base.csv`). First attempt meeting it goes to val unchanged; ≤ 10 attempts; each change and reason committed to `research/designs/2026-11-05-lk-appearance-trigger.iterations.md` before it runs.
- Duplicate runs, ≤ 4 workers, CSVs and tracker files byte-identical (`scripts/ab_check.sh`); timings only in `<out>.timing.json`.
- Compute reported per frame: decode_ms, embed_ms (sum of a frame's entries), next to the detector's 47–49 ms per call.
- Long jobs (> 10 min) are the Orchestrator's own background processes.

## Review Focus

- `signal=None` must not change a single byte of LK output — golden test `tests/golden/stride4_0032_40.txt` plus a stride-16 run with and without a stub signal that returns 0.0.
- Frame with zero reported tracks under the trigger: on_frame returns [] and the rule fires when credit ≥ 1 — test with a fixture frame range with no detections.
- A track whose LK box degenerates (MIN_POINTS not met, box unchanged; or box leaves the image): AppSignal gives app = 0.0, no crash — test.
- Mismatched rule/tracker (`frac_low_conf_app` with `--tracker kalman`, or `frac_low_conf_app_unc` with `--tracker lk`): rejected before any job runs — test.
- d3_attempt.sh stops (non-zero) if A ≠ B or the base CSV is not the LK base (meta `tracker` absent or "lk").

---

### Task 1: Signal hook in the LK tracker, AppSignal, D3 rule and scripts

**Files:**
- Modify: `sdb/track.py` (`run_sequence` signature and loop only), `sdb/appearance.py` (add `AppSignal`), `sdb/trigger.py` (rule `frac_low_conf_app`), `sdb/run_schedules.py`, `sdb/calibrate_tau.py`
- Create: `scripts/d3_attempt.sh`, `configs/d3_attempt01.json` (`"tau": null`)
- Test: `tests/test_track.py`, `tests/test_appearance.py`, `tests/test_trigger.py`, `tests/test_run_schedules.py`

**Interfaces:**
- Consumes: `Embedder`, `AppUncSignal` internals (`_embed`, `refs`, `STALE_FRAMES`), `parse_trigger_config`, `split_trigger_params`, `scripts/ab_check.sh`, `summarize_timing`.
- Produces:
  - `run_sequence(frame_files, dets, schedule, signal=None, timing: dict | None = None) -> (rows, n_calls)`; with `timing`, appends per-frame `flow_ms` (flow step for all tracks) to `timing["flow_ms"]`.
  - `class AppSignal(AppUncSignal)` overriding `on_frame` to return app.
  - `run_schedules --tracker lk --schedules trigger --trigger-config <frac_low_conf_app>` builds `AppSignal(Embedder(device), timing)` per job; timing summary includes flow_ms per frame.
  - `calibrate_tau --tracker lk --trigger-config configs/d3_attempt01.json --q 20` records AppSignal confidences under phase-0 stride 16 (embed device from the config).
  - `scripts/d3_attempt.sh NN`: as `scripts/d2_attempt.sh` with `--tracker lk`, base `results/d1_dev_base.csv` (its meta must have no `tracker` key or `"lk"`), runs under `runs/d3_dev/`, outputs `results/d3_dev_attemptNN.csv`, A/B through `scripts/ab_check.sh`, then `gate_stats validity` and `proxy`.

- [ ] **Step 1: Write the failing tests:**
  - `test_signal_none_byte_identical`: the existing golden test still passes, and a 40-frame stride-16 run with `signal=None` equals one with a stub signal returning `[0.0]*n` (rows identical).
  - `test_signal_call_order`: a recording stub sees on_frame on frames 2..40 only, on_match at each call frame with ≥ 1 pair, and on_frame's `tracks` are exactly the `misses == 0` tracks.
  - `test_app_signal_conf_is_cosine`: with a fake embedder, conf equals `e_now @ e_ref`; no reference → 0.0; zero embedding → 0.0.
  - `test_parse_d3_config`: accepts the D3 rule with all keys; rejects unknown keys, `tau: null`, budget ≠ 16, unknown embed_model; D1 and D2 configs parse unchanged.
  - `test_rule_tracker_mismatch_rejected`: `run_schedules` exits with an argparse error for D3 rule + `--tracker kalman` and D2 rule + `--tracker lk`, before writing outputs.
  - `test_trigger_cap_lk_app`: CPU embedder, `tau = 1.01`, the conftest fixture: calls == 1 + floor((n − 1)/16) on each sequence; a fixture variant with no detections on frames 10–30 runs without error.

- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_track.py tests/test_appearance.py tests/test_trigger.py tests/test_run_schedules.py -v` — Expected: new tests FAIL.

- [ ] **Step 3: Implement.** Smoke run (long-job §2): `--tracker lk --schedules trigger` on dancetrack0012 and dancetrack0032 with a scratch config (τ 0.5) under `runs/scratch/`, `--workers 2`; report command, wall time, peak RSS, timing summary; stop.

- [ ] **Step 4: Run** the full suite — Expected: PASS.

- [ ] **Step 5: Commit** `git add sdb scripts/d3_attempt.sh configs/d3_attempt01.json tests && git commit -m "D3: signal hook in LK tracker, AppSignal, frac_low_conf_app rule, attempt script"`.

### Task 2: Determinism, τ and dev iteration (Orchestrator)

- [ ] Duplicate smoke trigger run on dancetrack0032 (scratch τ 0.5): `scripts/ab_check.sh` on CSVs and tracker files. Mismatch: embedding to CPU (fixed 4 threads), log a decisions-log row; CPU mismatch too: stop, to the owner.
- [ ] τ calibration twice (identical printed value), write τ to `configs/d3_attempt01.json` and the iteration log, commit before attempt 1.
- [ ] Attempts NN = 01..10: commit change and reason first; run `scripts/d3_attempt.sh NN` in the background; accept only exit 0 (A == B, validity ok); commit CSV, meta, timing json; record the proxy lines. Failed attempt: the Named-risk diagnosis (Spearman of app and of frames since the call vs IoU to the best GT box, phase-0 stride 16) before the next change, committed under `research/diagnostics/`.
- [ ] First attempt meeting the proxy: Ledger `Ruling` pinning it (commit + config sha256) naming G-0007..G-0009, then Task 3. Ten without: `Direction-closed` negative, outcome note, claim audit, then the Goal 02 Concept-review (K reached).

### Task 3: Val gate (Orchestrator)

- [ ] Download `val.zip`, check sha256 `90ba30973761ce0b81a9654c11086d87537392475ac8bc666d842e645641277c`, record in `data_manifest/README.md`; build `runs/dets/val/` twice within the detection-cache tolerance.
- [ ] `run_schedules --tracker lk --schedules every stride16 trigger --trigger-config <pinned>` on the 25 val sequences, twice, A == B → `results/d3_val_gate.csv` (+ meta, timing); `gate_stats validity`; commit.
- [ ] Evaluate G-0007, G-0008, G-0009 once each (research-gate §3, blind recompute), then results-critique, claim audit, outcome note, Ledger, process log.
