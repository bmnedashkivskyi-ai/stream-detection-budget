# D6 Learned Call Policy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution mode:** subagent-driven-development for Tasks 1–2 (code); Tasks 3–5 run by the Orchestrator (detection cache, training logs, dev attempts and val are long jobs; gate evaluation; results text). Orchestrator call under delegation.

**Goal:** Train a box-error regressor on 15 non-dev train1 sequences, use it as the call rule of the 1-in-12 windowed schedule, iterate on the 5 dev sequences (≤ 10 attempts), and, if an attempt meets the dev proxy, evaluate G-0014 once on DanceTrack val.

**Architecture:** `FrameState` gains `track_ids`. New `sdb/policy.py`: online feature extractor, label e_t from GT, `PolicyTrigger` (a `WindowedTrigger` whose rule (i) is `model.predict(features) ≥ θ`). New `sdb/policy_log.py` (run the LK tracker + AppSignal on sequences under fixed strides, write feature/label rows), `sdb/policy_train.py` (fit, grouped CV report, θ, save model). `sdb/trigger.py` parses rule `windowed_policy`; `sdb/run_schedules.py` builds `PolicyTrigger`; `sdb/gate_stats.py` gains mode `G-0014` (same computation as G-0013). `scripts/d6_attempt.sh` mirrors `scripts/d5_attempt.sh`.

**Tech Stack:** as D5, plus scikit-learn (BSD-3) pinned in the venv.

**Spec:** research/designs/2026-11-06-learned-call-policy.md. Gate: research/gates/G-0014.toml.

## Global Constraints

- Training uses only the 15 non-dev train1 sequences (dancetrack0001, 0002, 0015, 0016, 0020, 0023, 0024, 0027, 0029, 0033, 0037, 0039, 0044, 0045, 0049); dev (0006, 0008, 0012, 0032, 0051) and val are never read by training, θ calibration or CV. Val is not downloaded before an attempt meets the proxy and its pin `Ruling` naming G-0014 is committed.
- `track_ids` addition leaves `run_sequence` rows byte-identical (golden test).
- Features at frame t (in this order, float64): (1) frames_since_call + 1; (2) n reported tracks; (3) n reported tracks − n at the last call; (4–7) appearance similarity of reported tracks: min, mean, 10th percentile, fraction < 0.811842942237854 (all 0 / 1.0 for fraction when no tracks, see tests); (8) median over tracks of each track's median FB error; (9) max of those medians; (10) max pairwise IoU among reported boxes; (11) number of pairs with IoU > 0.3; (12) mean box height / image height; (13) mean over tracks present at the last call of centre displacement since that call / box height (0 if none). Computed online only from `FrameState` and the AppSignal confidences.
- Label e_t = 1 − mean over the frame's gt.txt boxes of the best IoU with any reported box (`FrameState.track_boxes`); 0 if the frame has no GT box.
- Training rows: phase-0 strides 12, 16, 24 with AppSignal on CUDA; a row per frame t ≥ 2 with frames_since_call + 1 in [9, 16] (min_gap..max_gap of attempt 1). Superseded by OC-059 (2026-11-06): call frames are logged too (pre-call view, `is_call` column) and used in training; θ uses the stride-12 rows with gap 12, which are the call frames; `early_stopping=False` (OC-060).
- Model: `HistGradientBoostingRegressor(loss="squared_error", max_iter=200, learning_rate=0.1, max_leaf_nodes=15, random_state=0)`; saved with joblib under `runs/policy/`; sha256 in the config and checked at load (mismatch = error).
- θ = median of predicted e_t over training rows from stride 12 with frames_since_call + 1 == 12.
- Pre-registered stop: grouped 5-fold CV (groups = sequences, `GroupKFold(5)`) Spearman of predicted vs true e_t must be ≥ Spearman(|feature 1| vs e_t on the same rows) + 0.05, else stop before attempt 1 and report to the owner.
- Rule `windowed_policy` config keys: `rule, budget (12), W, A, B, min_gap, max_gap, theta, model_path, model_sha256, embed_model, embed_device`; reject unknown keys, budget ≠ 12, A ≠ W // budget, missing or mismatching model sha. Attempt 1: W 96, A 8, B 2, min_gap 9, max_gap 16, θ from training.
- Dev base `results/d5_dev_base.csv` reused; proxy `gate_stats proxy-s8 results/d5_dev_base.csv results/d6_dev_attemptNN.csv` ≥ 0; N = 10; iteration log `research/designs/2026-11-06-learned-call-policy.iterations.md`; duplicate runs A/B, ≤ 4 workers.

## Review Focus

- A frame with no reported tracks, or with tracks but none present at the last call: features finite (no NaN), as specified (test).
- Label on a frame with GT boxes and no reported boxes is 1.0; with no GT boxes 0.0; identical boxes 0.0 (test).
- `PolicyTrigger` with a model that always predicts above θ: calls ≤ 1 + (n − 1)//12 and no two calls closer than min_gap except via catch-up (test with a stub model).
- Config with a model file whose sha256 differs from `model_sha256`: rejected before any job runs (test).
- Features never read future frames or GT: `policy.features(st, state)` gets only a `FrameState` and the extractor's own past state (test by construction: signature and a run where GT is absent).

---

### Task 1: track_ids, features, label, training logger

**Files:** Modify `sdb/track.py` (`FrameState.track_ids`, filled in `run_sequence`); Create `sdb/policy.py` (`FeatureState`, `features(st, fstate) -> np.ndarray`, `box_error(gt_boxes, rep_boxes) -> float`, `load_gt(seq_dir) -> dict[int, np.ndarray]`), `sdb/policy_log.py` (CLI: `--data --dets --seqs --strides 12 16 24 --min-gap 9 --max-gap 16 --out rows.npz --workers`); Test `tests/test_policy.py`, `tests/test_track.py`.

- [ ] Failing tests for Review Focus lines 1, 2, 5 and the golden byte-identity; run, keep RED output.
- [ ] Implement; `policy_log` writes `X` (n, 13), `y` (n,), `seq` (n,), `stride` (n,), `gap` (n,) and a meta json (argv, git commit, dets sha256).
- [ ] Smoke: `policy_log` on dancetrack0001 only with `--strides 12 --workers 1` into `runs/scratch/`; report rows, wall time, NaN count; stop.
- [ ] Full suite PASS; commit.

### Task 2: training, PolicyTrigger, runner, attempt script

**Files:** Create `sdb/policy_train.py` (CLI: `--rows rows.npz --out-model runs/policy/model_NN.joblib --report out.json`; prints CV Spearman of model and of feature 1, the stop verdict, θ, model sha256), `scripts/d6_attempt.sh`; Modify `sdb/policy.py` (`PolicyTrigger`), `sdb/trigger.py` (`windowed_policy`), `sdb/run_schedules.py`, `sdb/gate_stats.py` (mode `G-0014` = G-0013's computation); Test `tests/test_policy.py`, `tests/test_trigger.py`, `tests/test_run_schedules.py`, `tests/test_gate_stats.py`. Add `scikit-learn` and `joblib` to the venv; record versions in `data_manifest/README.md`.

- [ ] Failing tests for Review Focus lines 3, 4, a `windowed_policy` parse test, a `G-0014 == G-0013` value test on a hand-built CSV, and a train-on-synthetic-rows test (deterministic: two fits give identical predictions); RED.
- [ ] Implement. Smoke: train on the Task 1 smoke rows into `runs/scratch/`, then `run_schedules --schedules trigger` with a scratch `windowed_policy` config on dancetrack0012 and 0032, `--workers 2`; report calls vs cap, wall time; stop.
- [ ] Full suite PASS; commit.

### Task 3: training data and model (Orchestrator, long jobs)

- [ ] `sdb.detect` on the 15 training sequences twice (`runs/dets/train1` and `runs/dets_check/train1`), `sdb.compare_dets` within tolerance; record dets sha256 in `data_manifest/README.md`.
- [ ] `policy_log` on the 15 sequences (strides 12, 16, 24), twice, rows A == B; `policy_train` → model, CV report, θ; commit report and config `configs/d6_attempt01.json`. Stop rule checked here.

### Task 4: dev iteration (Orchestrator)

- [ ] Attempts as D5 with `scripts/d6_attempt.sh NN`; per attempt the call-source and gap diagnostic and the dev Spearman diagnostic (predicted vs true e_t vs frames since the last call, phase-0 stride 12, exploratory).
- [ ] First attempt meeting the proxy: pin `Ruling` naming G-0014, then Task 5; else `Direction-closed`, outcome note, claim audit.

### Task 5: val gate (Orchestrator)

- [ ] As D5 Task 4 with `results/d6_val_gate.csv` and mode `G-0014`.
