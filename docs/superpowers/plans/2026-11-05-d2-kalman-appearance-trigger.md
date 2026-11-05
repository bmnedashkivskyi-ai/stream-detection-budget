# D2 Kalman + Appearance Budgeted Trigger Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution mode:** subagent-driven-development for Tasks 1–3 (code); Tasks 4–6 are run by the Orchestrator itself (research-cycle step 4 answers: evaluates gates — yes; runs long jobs — yes (val download, val detection, val schedules); more than 3 tasks — yes; changes text stating results — yes; therefore not lite mode). Execution mode: orchestrator call under the owner's delegation (decisions-log OC-016).

**Goal:** Build a SORT-style Kalman tracker and an appearance-and-uncertainty confidence signal, measure Kalman baselines on 5 train dev sequences, iterate the D1 budgeted trigger on that signal (≤ 10 attempts), and, if an attempt meets the dev proxy, evaluate G-0004..G-0006 once on DanceTrack val.

**Architecture:** Detections stay cached per frame (`sdb/detect.py`). A new `sdb/kalman.py` holds the filter and `run_sequence_kf`, a drop-in for `sdb/track.run_sequence` whose boxes and IDs depend only on the call frames. A new `sdb/appearance.py` computes ResNet-18 embeddings and per-track `conf`; it is only constructed for trigger runs and for τ calibration. `sdb/run_schedules.py` and `sdb/calibrate_tau.py` gain `--tracker {lk,kalman}`; `sdb/trigger.py` accepts the D2 config keys; timings go to a side file never byte-checked.

**Tech Stack:** Python 3.12 venv (`.venv`), torch 2.5.1/torchvision 0.20.1 (cu124), OpenCV 4.10 headless, numpy 1.26.4, scipy 1.14.1, vendored TrackEval 12c8791, pytest 8.3.3.

**Spec:** research/designs/2026-11-05-kalman-appearance-trigger.md (approved under delegation, 2026-11-05). Gates: research/gates/G-0004.toml, G-0005.toml, G-0006.toml. Orchestrator calls: research/decisions-log.md.

## Global Constraints

- Val (DanceTrack val, 25 sequences) is not downloaded, read or scored before an attempt meets the dev proxy and its pin `Ruling` naming G-0004..G-0006 is committed.
- Dev data: train1 sequences dancetrack0006, 0008, 0012, 0032, 0051 only; detector cache `runs/dets/train1/*.npz` (unchanged).
- Kalman (OC-002, OC-013): state (cx, cy, a, h, vcx, vcy, va, vh), constant velocity, dt = 1 frame; `std_weight_position = 1/20`, `std_weight_velocity = 1/160`; process noise per predict: position std [w_p·h, w_p·h, 1e-2, w_p·h], velocity std [w_v·h, w_v·h, 1e-5, w_v·h]; measurement std [w_p·h, w_p·h, 1e-1, w_p·h]; initial std [2·w_p·h, 2·w_p·h, 1e-2, 2·w_p·h, 10·w_v·h, 10·w_v·h, 1e-5, 10·w_v·h], with h the current mean height (ByteTrack `KalmanFilterXYAH`). Written from the equations, not copied.
- Association and track life (OC-003): detections with score ≥ 0.5; IoU ≥ 0.3 Hungarian on predicted boxes; unmatched detection starts a track; removed after MAX_MISSES = 2 consecutive unmatched calls; report only `misses == 0`; reported box = posterior mean at a matched call, predicted mean otherwise.
- Appearance never enters association (OC-004): `run_sequence_kf` output rows must be byte-identical with and without a signal attached.
- Embedding (OC-006): torchvision `resnet18`, `ResNet18_Weights.IMAGENET1K_V1`, `fc = Identity` (512-d), crop of the box from the full-resolution RGB frame clipped to the image (boxes under 2 px in width or height after clipping: `app = 0.0`), resized to 256×128 (h×w) bilinear, ImageNet mean/std, L2-normalised; eval mode, `torch.use_deterministic_algorithms(True)`, `cudnn.benchmark = False`, env `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- Signal (OC-007): per reported track, `app = cos(e_pred, e_ref)` with `e_ref` from the detection box at its last match; `unc = sqrt(P[0,0] + P[1,1]) / h` from the predicted covariance; `conf = app · exp(−unc)`.
- Budget and rule: `BudgetedTrigger` unchanged (credit 1/16 per frame from frame 2, call iff credit ≥ 1 and (fraction of reported tracks with conf < τ ≥ φ, or no reported tracks, or credit ≥ C_max)); calls ≤ 1 + floor((n − 1)/16).
- Attempt 1 (OC-009): C_max = 4, φ = 0.25, min_gap = 0, τ = 20th percentile (numpy default) of `conf` of reported tracks, frames ≥ 2, phase-0 stride 16, Kalman tracker, 5 dev sequences.
- An attempt changes one thing in the schedule: its rule, inputs, numbers, or the embedding model feeding `app`. Tracker, detector, association, credit construction and 1/16 are fixed. Each change and its reason are committed to `research/designs/2026-11-05-kalman-appearance-trigger.iterations.md` before it runs.
- Stride 16 phase p calls frame 1 and every t with (t − 1 − p) mod 16 = 0; per-sequence HOTA = mean over p = 0..15.
- Dev proxy: mean per-seq HOTA(trigger) ≥ mean per-seq HOTA(every) − 5, and (mean T − mean S)/mean S ≥ 0.05. First attempt meeting it goes to val unchanged; at most 10 attempts.
- Stops before attempt 1 (OC-010, OC-013): Kalman dev mean HOTA(every) < 30.84 − 2.0 or 16-phase stride 16 < 24.36 − 2.0 → stop, to the owner; dev mean HOTA(every) < 1.05 · mean HOTA(stride 16) → stop, to the owner.
- Every result-producing run is computed twice, ≤ 4 workers, accepted only if CSVs (and tracker files) are byte-identical (owner Ruling "Host CPU instability"). Timings are written only to `<out>.timing.json`, never to the CSV.
- Compute is reported (owner Ruling "Goal 02 appearance feature"): mean and median ms per frame of crop+embedding (GPU synchronised) and of the Kalman step, per sequence, next to the detector's 47–49 ms per call.
- Long jobs (> 10 min) are the Orchestrator's own background processes (long-job skill). Data, runs, weights stay out of git; ResNet-18 weights recorded in `data_manifest/README.md` with sha256; raw gate CSV is committed.

## Review Focus

- Track whose predicted box leaves the image or shrinks below 2 px: the embedder must not crash and the track gets `app = 0.0` — test in Task 2.
- Frame with zero reported tracks: the embedder is not called with an empty batch (or handles it) and the rule still fires when credit ≥ 1 — test in Task 2 and Task 3.
- Kalman height going non-positive after a long predict on a shrinking track: reported box must stay finite and w, h > 0 or the track is not reported — test in Task 1.
- Detection cache with frames that have no detections at a call frame: every track gets a miss, none crash — test in Task 1.
- Two embedder processes on the same crops give byte-identical outputs — the determinism check in Task 4 Step 1 (an orchestrator run, not a unit test).

---

### Task 1: Kalman tracker

**Files:**
- Create: `sdb/kalman.py`
- Test: `tests/test_kalman.py`

**Interfaces:**
- Consumes: `sdb.track.iou_matrix`, `match`, `FrameState`, `Schedule`, `stride_schedule`, `DET_SCORE`, `IOU_MATCH`, `MAX_MISSES`.
- Produces:
  - `class KalmanXYAH` with `initiate(xyah: np.ndarray) -> tuple[np.ndarray, np.ndarray]` (mean (8,), cov (8,8)), `predict(mean, cov) -> (mean, cov)`, `update(mean, cov, xyah) -> (mean, cov)`.
  - `xyxy_to_xyah(b: np.ndarray) -> np.ndarray`, `xyah_to_xyxy(m: np.ndarray) -> np.ndarray`.
  - `@dataclass KTrack: tid: int, mean: np.ndarray, cov: np.ndarray, misses: int = 0` with property `box -> np.ndarray` (x1,y1,x2,y2).
  - `Signal = Callable[[int, list[KTrack], dict[int, np.ndarray]], list[float]]`-like protocol: an object with `on_frame(t: int, frame_path: Path, tracks: list[KTrack]) -> list[float]` (conf per track, same order) and `on_match(t: int, frame_path: Path, tracks: list[KTrack], det_boxes: np.ndarray) -> None` (sets references for matched/new tracks).
  - `run_sequence_kf(frame_files: list[Path], dets: dict, schedule: Schedule, signal=None) -> tuple[list[tuple], int]`, same row format and return as `sdb.track.run_sequence`. Without a signal, `FrameState.track_confs` is `[1.0] * n_reported`; images are not read. `FrameState.track_boxes` and `image_size` are filled (size from the first image only when a signal is attached, else (0, 0)).

- [ ] **Step 1: Write the failing tests** in `tests/test_kalman.py`:
  - `test_xyah_roundtrip`: `xyah_to_xyxy(xyxy_to_xyah(b))` equals `b` within 1e-6 for `b = [10, 20, 50, 120]`.
  - `test_initiate_cov`: for h = 100, `cov[0,0] == (2*100/20)**2`, `cov[4,4] == (10*100/160)**2`, `cov[2,2] == 1e-4`.
  - `test_predict_constant_velocity`: mean with vcx = 3 moves cx by 3 per predict; cov[0,0] grows strictly.
  - `test_update_pulls_to_measurement`: after `update` with a measurement 10 px right, cx moves right by between 0 and 10 px and cov[0,0] shrinks.
  - `test_stride_rows_deterministic`: on a synthetic 40-frame `dets` (3 boxes moving 2 px/frame; `n_frames` key set; dummy `frame_files` paths that do not exist), `run_sequence_kf` with `stride_schedule(16, 0)` twice gives identical rows, and `n_calls == 3`.
  - `test_signal_does_not_change_rows`: same input, with a stub signal returning `[0.0]*len(tracks)` vs `None`, rows identical.
  - `test_empty_call_frame`: a call frame with no detections increments misses; after 3 such calls a track is gone; no exception.
  - `test_shrinking_track_reported_finite`: a track with vh = −5 predicted for 30 frames: every reported row has finite w > 0, h > 0 (a track whose predicted h ≤ 1 px is not reported).

- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_kalman.py -v` — Expected: FAIL (module not found).

- [ ] **Step 3: Implement `sdb/kalman.py`** per the Global Constraints values. Tracks are predicted every frame from frame 2 before the schedule is asked; at a call, match predicted boxes to detections, update matched, `misses += 1` for unmatched, drop `misses > MAX_MISSES`, create new tracks, then `signal.on_match` if a signal is attached; on every frame ≥ 2 the signal's `on_frame` gives `track_confs` for reported tracks before the schedule decision. Predicted h ≤ 1 px: not reported.

- [ ] **Step 4: Run** the tests — Expected: PASS. Also `.venv/bin/python -m pytest -q` — all existing tests still pass.

- [ ] **Step 5: Commit** `git add sdb/kalman.py tests/test_kalman.py && git commit -m "D2: Kalman tracker (run_sequence_kf)"`.

### Task 2: Appearance embedder and confidence signal

**Files:**
- Create: `sdb/appearance.py`
- Modify: `data_manifest/README.md` (ResNet-18 weights row), `requirements.txt` only if a new package is needed (none expected)
- Test: `tests/test_appearance.py`

**Interfaces:**
- Consumes: `KTrack`, the signal protocol of Task 1.
- Produces:
  - `class Embedder(device: str = "cuda")` with `__call__(rgb: np.ndarray (H,W,3) uint8, boxes: np.ndarray (N,4)) -> np.ndarray (N,512) float32`, L2-normalised; rows for boxes under 2 px after clipping are zeros; N = 0 returns shape (0, 512) without running the model. Sets the determinism flags of the Global Constraints in `__init__`.
  - `class AppUncSignal(embedder: Embedder, timing: dict | None = None)` implementing `on_frame` / `on_match` of Task 1: `conf = app · exp(−unc)`, `app = float(e_pred @ e_ref)`, `app = 0.0` when either embedding is zero. Frames are read once per frame with `cv2.imread` + BGR→RGB. If `timing` is a dict, appends per-frame `embed_ms` (with `torch.cuda.synchronize()` on CUDA) and `n_boxes`.
  - `confidence(app: float, cov: np.ndarray, h: float) -> float`.

- [ ] **Step 1: Write the failing tests** in `tests/test_appearance.py` (CPU device so they run anywhere):
  - `test_confidence_formula`: `confidence(0.8, cov, 100)` with `cov[0,0] = 9, cov[1,1] = 16` equals `0.8 * exp(-0.05)` within 1e-9.
  - `test_embedder_shape_and_norm`: a 200×300 random image, 2 boxes → shape (2, 512), row norms 1 within 1e-5.
  - `test_embedder_degenerate_and_empty`: a box fully outside the image and a 1-px box → zero rows; zero boxes → shape (0, 512).
  - `test_embedder_deterministic_same_process`: two calls on the same input are byte-identical (`np.array_equal`).
  - `test_signal_zero_tracks`: `on_frame` with no tracks returns `[]` and does not call the model.

- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_appearance.py -v` — Expected: FAIL.

- [ ] **Step 3: Implement** `sdb/appearance.py`. Download the weights through torchvision once; record path, URL and sha256 in `data_manifest/README.md` (licence: torchvision BSD-3-Clause code; weights trained on ImageNet-1K, ImageNet terms of access, non-commercial research).

- [ ] **Step 4: Run** the tests — Expected: PASS; full suite passes.

- [ ] **Step 5: Commit** `git add sdb/appearance.py tests/test_appearance.py data_manifest/README.md && git commit -m "D2: ResNet-18 appearance embedder and conf signal"`.

### Task 3: Runner, calibration and attempt script for the Kalman tracker

**Files:**
- Modify: `sdb/run_schedules.py`, `sdb/calibrate_tau.py`, `sdb/trigger.py`, `sdb/baseline_curve.py`
- Create: `scripts/d2_attempt.sh`, `configs/d2_attempt01.json` (with `"tau": null`)
- Test: `tests/test_run_schedules.py`, `tests/test_trigger.py` (extend)

**Interfaces:**
- Consumes: `run_sequence_kf`, `AppUncSignal`, `Embedder`.
- Produces:
  - `run_schedules --tracker {lk,kalman}` (default `lk`, so D1 results stay reproducible). With `kalman`, every/stride16 use `run_sequence_kf` with no signal; trigger uses `AppUncSignal(Embedder(device))`. Trigger config `rule: "frac_low_conf_app_unc"` with keys `tau, phi, c_max, budget, min_gap, embed_model ("resnet18_imagenet1k_v1"), embed_device ("cuda" | "cpu")`; the config sha covers these. Per-job timing summary (mean/median embed ms per frame, mean Kalman ms per frame, frames) written to `<out>.timing.json`, not the CSV. `--tracker` is recorded in the meta json.
  - `calibrate_tau --tracker kalman [--embed-device cuda]` records `conf` of reported tracks under phase-0 stride 16 with `AppUncSignal` attached (the signal does not change the tracking, Task 1 test).
  - `baseline_curve --tracker kalman` with `--strides 1 2 4 8 16 32` (stride 16 at phase 0 here; the 16-phase mean comes from `run_schedules`).
  - `scripts/d2_attempt.sh NN`: as `scripts/d1_attempt.sh` with `--tracker kalman`, base `results/d2_dev_base.csv`, runs under `runs/d2_dev/`, A/B byte check, then `gate_stats validity` and `gate_stats proxy`; ≤ 4 workers; GPU embedding jobs run with `--workers` ≤ 4 sharing one GPU.

- [ ] **Step 1: Write the failing tests**:
  - `test_parse_d2_config`: `parse_trigger_config` accepts the D2 rule with all keys, rejects an unknown `embed_model`, rejects `tau: null`, returns the sha of the bytes.
  - `test_run_schedules_kalman_stride_smoke`: on a 2-sequence fixture (existing `tests/golden` style), `--tracker kalman --schedules every stride16` writes 34 rows, no timing in the CSV columns (columns equal `FIELDS`).
  - `test_trigger_cap_kalman`: a trigger run with `tau = 1.01` (always low) respects 1 + floor((n−1)/16) on every sequence (CPU embedder).

- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_run_schedules.py tests/test_trigger.py -v` — Expected: FAIL.

- [ ] **Step 3: Implement** the options above. Smoke run (long-job §2): 2 dev sequences, one of them the largest (dancetrack0012), schedules every + trigger with `tau = 0.5`, `--workers 2`; report peak worker RSS and the command, then stop. Do not run the full dev jobs.

- [ ] **Step 4: Run** the full suite — Expected: PASS.

- [ ] **Step 5: Commit** `git add sdb scripts/d2_attempt.sh configs/d2_attempt01.json tests && git commit -m "D2: runner, tau calibration and attempt script for the Kalman tracker"`.

### Task 4: Determinism, baselines and stop checks (Orchestrator)

- [ ] **Step 1:** Determinism (OC-014): embed the crops of 50 frames of dancetrack0006 in two separate processes; `cmp` the saved arrays. Then one duplicate smoke trigger run on dancetrack0032 (`tau = 0.5`) A/B, `cmp` CSV and tracker files. If either differs: switch `embed_device` to `cpu` with `torch.set_num_threads(4)`, repeat, record a decisions-log row; if CPU also differs, stop and go to the owner.
- [ ] **Step 2:** Kalman baseline curve on dev, run twice, byte-compared: `baseline_curve --tracker kalman --strides 1 2 4 8 16 32` → `results/d2_baseline_curve_train_dev.csv` (+ meta). Commit.
- [ ] **Step 3:** `results/d2_dev_base.csv`: `run_schedules --tracker kalman --schedules every stride16`, twice, byte-compared. Commit.
- [ ] **Step 4:** Stop checks (OC-013, OC-010) from `d2_dev_base.csv` with a printed command: every ≥ 28.84 and stride16 ≥ 22.36 and every ≥ 1.05 · stride16. Any failure: stop, write the numbers to the iteration log, go to the owner. Commit the check output under `research/diagnostics/`.
- [ ] **Step 5:** τ calibration (twice, identical), write τ to `configs/d2_attempt01.json` and the iteration log; commit before attempt 1 runs. Process log: lost compute, dispatches.

### Task 5: Dev iteration (Orchestrator)

- [ ] For attempt NN = 01..10: commit the change and its reason to the iteration log (and `configs/d2_attemptNN.json`); run `scripts/d2_attempt.sh NN` in the background (one notification); accept only A == B and `validity ok`; commit the CSV, meta and timing json; record the proxy lines in the iteration log. Failed attempt: run the diagnosis of the Named risk (Spearman of `app`, `conf`, frames since call vs IoU to the best GT box, phase-0 stride 16) before choosing the next change; commit it under `research/diagnostics/`.
- [ ] First attempt meeting the proxy: pin it in a Ledger `Ruling` naming G-0004..G-0006 (commit + config sha256), then Task 6. Ten attempts without it: `Direction-closed` negative, val not run, outcome note, claim audit, process log.

### Task 6: Val gate (Orchestrator)

- [ ] Download `val.zip`, check sha256 `90ba30973761ce0b81a9654c11086d87537392475ac8bc666d842e645641277c`, record in `data_manifest/README.md`; build `runs/dets/val/` twice with the detection-cache tolerance of the owner Ruling.
- [ ] `run_schedules --tracker kalman --schedules every stride16 trigger --trigger-config <pinned>` on the 25 val sequences, twice, byte-compared → `results/d2_val_gate.csv` (+ meta, timing json); `gate_stats validity`; commit.
- [ ] Evaluate G-0004, G-0005, G-0006 once each per research-gate §3 (gate_check check, own recompute, blind recompute by a fresh subagent, `gate_check evaluate`, `Gate-evaluated` entries), then results-critique, claim audit, outcome note, Ledger, process log.
