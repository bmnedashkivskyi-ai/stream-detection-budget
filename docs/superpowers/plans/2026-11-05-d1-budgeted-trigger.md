# D1 Budgeted Confidence Trigger Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution mode:** subagent-driven-development for Tasks 1–3 (code); Tasks 4–5 are run by the Orchestrator itself (research-cycle step 4 answers: the plan evaluates gates — yes; runs long jobs — yes (val download, val detection, val schedules); more than 3 tasks — yes; changes text stating results — yes; therefore not lite mode).

**Goal:** Build the budgeted confidence-trigger schedule, iterate it on 5 train dev sequences (≤ 10 attempts), and, if an attempt meets the dev proxy, evaluate gates G-0001..G-0003 once on DanceTrack val.

**Architecture:** Detections are cached per frame (`sdb/detect.py`); a schedule decides which frames read them; the LK tracker (`sdb/track.py`) carries boxes between calls. A new `sdb/trigger.py` holds the budgeted trigger; `sdb/run_schedules.py` runs every-frame, 16-phase stride 16 and a trigger config over a split and writes one raw CSV; `sdb/gate_stats.py` prints the three gate values from that CSV.

**Tech Stack:** Python 3.12 venv (`.venv`), torch 2.5.1/torchvision 0.20.1 (cu124), OpenCV 4.10 headless, numpy 1.26.4, scipy 1.14.1, vendored TrackEval 12c8791, pytest (add `pytest==8.3.3` to requirements.txt in Task 1).

**Spec:** research/designs/2026-11-05-budgeted-confidence-trigger.md (approved 2026-11-05). Gates: research/gates/G-0001.toml, G-0002.toml, G-0003.toml.

## Global Constraints

- Val (DanceTrack val, 25 sequences) is not downloaded, read or scored before an attempt meets the dev proxy and its pin `Ruling` naming G-0001..G-0003 is committed.
- Dev data: train1 sequences dancetrack0006, 0008, 0012, 0032, 0051 only.
- Budget: calls on an n-frame sequence ≤ 1 + floor((n − 1)/16); credit += 1/16 per frame from frame 2, before the decision; call allowed iff credit ≥ 1; a call costs 1.
- Attempt 1 numbers: C_max = 4, φ = 0.25, τ = 20th percentile (numpy default) of reported-track confidences, frames ≥ 2, under phase-0 stride 16 on dev; if that is 1.0 then τ = 1.0; trigger tests `conf < τ`.
- An attempt may change only which frames are called; tracker boxes/IDs as a function of call frames, detector, association (DET_SCORE 0.5, IOU_MATCH 0.3, MAX_MISSES 2, GRID 8, FB_MAX 1.0, FLOW_SCALE 0.5), credit construction and 1/16 are fixed.
- Stride 16 phase p calls frame 1 and every t with (t − 1 − p) mod 16 = 0; its per-sequence HOTA is the mean over p = 0..15.
- Dev proxy: mean per-seq HOTA(trigger) ≥ mean per-seq HOTA(every) − 5, and (mean T − mean S)/mean S ≥ 0.05.
- First attempt meeting the proxy goes to val unchanged; at most 10 attempts; each attempt's change and reason are written to `research/designs/2026-11-05-budgeted-confidence-trigger.iterations.md` and committed before it runs.
- Long jobs (> 10 min) are the Orchestrator's own background processes (long-job skill). Data, runs, weights stay out of git; raw gate CSV is committed.

## Review Focus

- Sequence where the trigger never fires: credit saturates at C_max and full-credit calls keep calls near the budget — test that calls equal 1 + floor((n−1)/16) when the trigger is always false.
- Trigger always true: calls must still respect the cap — test with always-low confidences.
- Frame with zero reported tracks: the rule fires when credit ≥ 1, never when credit < 1.
- Short sequence (n < 17): exactly one call allowed (frame 1) — test n = 10.
- Widening `FrameState` must not change tracker output: stride output byte-identical to the committed baseline code on a 40-frame clip.

---

### Task 1: Widen FrameState and add phased stride

**Files:**
- Modify: `sdb/track.py` (`FrameState`, `stride_schedule`, `run_sequence`)
- Modify: `requirements.txt` (add `pytest==8.3.3`)
- Test: `tests/test_track.py`

**Interfaces:**
- Produces: `FrameState(frame: int, frames_since_call: int, track_confs: list[float], track_boxes: np.ndarray (N,4) float32, track_fb: list[np.ndarray], image_size: tuple[int,int] (w,h))` — only reported tracks (`misses == 0`), confidences read after the flow step and before any call on that frame. `stride_schedule(k: int, phase: int = 0) -> Schedule`. `flow_box(...)` additionally returns the per-point FB error array: `-> tuple[np.ndarray, float, np.ndarray]`. `run_sequence(frame_files, dets, schedule) -> tuple[list[tuple], int]` unchanged.

- [ ] **Step 1: Write failing tests** — `test_stride_phase_calls`: for n = 40, `stride_schedule(16, phase=3)` with the frame-1 rule calls frames {1, 4, 20, 36}; `test_framestate_only_reported_tracks`: a schedule that records `FrameState`s sees `len(track_confs) == len(track_boxes)` and no track with misses > 0; `test_stride_output_unchanged`: running stride 4 on the first 40 frames of dancetrack0032 (skip if data absent) gives MOT rows equal to those of the code at commit 10aa45b (golden file generated in Step 0 from `git show 10aa45b:sdb/track.py`, stored in `tests/golden/stride4_0032_40.txt`).
- [ ] **Step 2: Run `.venv/bin/python -m pytest tests/test_track.py -v`** — expected: FAIL (phase arg, new fields).
- [ ] **Step 3: Implement** the Interfaces above. `run_sequence` builds `FrameState` from tracks with `misses == 0`.
- [ ] **Step 4: Run tests** — expected: PASS.
- [ ] **Step 5: Commit** `git add sdb/track.py tests/ requirements.txt && git commit -m "track: phased stride, wider FrameState (no change to tracker output)"`.

### Task 2: Budgeted trigger schedule

**Files:**
- Create: `sdb/trigger.py`
- Create: `configs/d1_attempt01.json` (τ filled in by Task 3)
- Test: `tests/test_trigger.py`

**Interfaces:**
- Consumes: `FrameState`, `Schedule` from Task 1.
- Produces: `class BudgetedTrigger` with `__init__(self, tau: float, phi: float, c_max: float, budget: int = 16)`, `__call__(self, st: FrameState) -> bool` (stateful; called once per frame from frame 2), `calls: int` (excluding frame 1); `load_trigger(path: Path) -> BudgetedTrigger` reading JSON keys `tau`, `phi`, `c_max`, `budget`, `rule` (`"frac_low_conf"` for attempt 1); `config_sha256(path: Path) -> str`.

- [ ] **Step 1: Write failing tests** — `test_cap_always_true` (n frames 2..n all low-confidence, n ∈ {10, 17, 1203}: 1 + calls == 1 + floor((n−1)/16)); `test_never_trigger_uses_budget` (confidences all 1.0, n = 1203: 1 + calls == 1 + floor(1202/16)); `test_no_tracks_fires_when_credit` (empty track list fires at the first frame where credit ≥ 1, i.e. frame 17, not before); `test_threshold_strict` (all confs == τ never trigger by rule (i)); `test_phi` (4 tracks, 1 below τ fires at φ = 0.25, not at φ = 0.3).
- [ ] **Step 2: Run `.venv/bin/python -m pytest tests/test_trigger.py -v`** — FAIL.
- [ ] **Step 3: Implement.** Credit starts at 0; each call adds 1/16 then decides: fire iff credit ≥ 1 and (rule(i) or credit ≥ c_max); on fire credit −= 1.
- [ ] **Step 4: Run tests** — PASS.
- [ ] **Step 5: Commit.**

### Task 3: Schedule runner, τ calibration, gate statistics

**Files:**
- Create: `sdb/run_schedules.py`, `sdb/calibrate_tau.py`, `sdb/gate_stats.py`
- Test: `tests/test_gate_stats.py`

**Interfaces:**
- Consumes: `run_sequence`, `stride_schedule(k, phase)`, `write_mot` (Task 1); `load_trigger`, `config_sha256` (Task 2); `evaluate(gt_folder, trackers_folder, seqs)` (`sdb/evaluate.py`).
- Produces:
  - `python -m sdb.run_schedules --data DIR --dets DIR --seqs ... --schedules every stride16 trigger --trigger-config PATH --runs DIR --out CSV --workers 8`: writes CSV columns `schedule,phase,seq,calls,frames,HOTA,DetA,AssA,MOTA,IDF1,IDSW,config_sha256` (one row per schedule×phase×seq; `phase = -1` for every/trigger). Before writing anything it asserts trigger calls ≤ 1 + floor((n−1)/16) on every sequence and exits non-zero otherwise. Writes atomically (tmp then rename). Parallel over (schedule, phase, seq) with `multiprocessing` (spawn); TrackEval per schedule-phase over all seqs.
  - `python -m sdb.calibrate_tau --data DIR --dets DIR --seqs ... --q 20` prints τ (full precision) last, from reported-track confidences at frames ≥ 2 under phase-0 stride 16.
  - `python -m sdb.gate_stats CSV {G-0001|G-0002|G-0003|proxy}` prints the value last with `repr()`, implementing exactly the metric texts in research/gates/G-0001..3.toml (−1e9 on a malformed file). `proxy` prints both dev proxy quantities on one line each, for dev CSVs (5 sequences, same layout).
- [ ] **Step 1: Write failing tests** for `gate_stats` on a synthetic 25-seq CSV with known T, S, E (e.g. T = S + 1.5, S = 20, E = 24 for all seqs: G-0001 = 0.075, G-0002 = −2.5, G-0003 = 1.5), a malformed CSV (24 seqs → −1e9), and a CSV with 15 stride phases for one seq (→ −1e9).
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement** the three modules.
- [ ] **Step 4: Run tests** — PASS. Smoke: `run_schedules` on the 40-frame smoke clips (2 seqs, one 1920-wide) with `--workers 2`; report peak RSS per worker and the exact full command for dev. Do not run the full dev job.
- [ ] **Step 5: Commit.**

### Task 4: Dev iteration (Orchestrator)

- [ ] Run `calibrate_tau` on dev; write τ into `configs/d1_attempt01.json`; open the iteration log with attempt 1 (rule, numbers, τ, config sha256); commit.
- [ ] Run `run_schedules` on dev with every, stride16 (16 phases), trigger attempt 1 → `results/d1_dev_attempt01.csv` (background job; done = exit 0 and 5 × 18 rows). Commit CSV.
- [ ] `gate_stats results/d1_dev_attempt01.csv proxy`. Proxy met → Task 5. Not met → diagnose (calls vs frames where stride-16 matched IoU drops), write attempt k+1's single change and reason to the log, commit, run trigger-only for attempt k+1 (every/stride rows reused by reference to attempt 1's CSV), repeat up to attempt 10.
- [ ] Attempt 10 without the proxy: `Direction-closed` negative in the Ledger, Goal Note line updated, val untouched; stop and report to the owner.

### Task 5: Val gate (Orchestrator)

- [ ] Ledger `Ruling` pinning the selected attempt (commit hash, config path, sha256) and naming G-0001..G-0003; commit.
- [ ] Download val.zip (background; sha256 90ba3097…7c from data_manifest), unpack to `data/dancetrack/val`.
- [ ] Detect val (background; ~25 min).
- [ ] `run_schedules` on val, 25 seqs, every + stride16 + pinned trigger → `results/d1_val_gate.csv` (background; done = exit 0 and 25 × 18 rows). Commit CSV alone.
- [ ] `gate_check.py check`; per gate: own `gate_stats` value, blind recompute subagent (brief: metric text + raw path only), `gate_check.py evaluate`, `check --recompute`, `Gate-evaluated` entry; commit each gate with its Ledger entry.
- [ ] results-critique; claim-audit before any text stating results; Direction-closed (positive or negative); process-log update.
