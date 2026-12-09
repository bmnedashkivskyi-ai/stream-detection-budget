# D22 Segment-DP Call-Timing Oracle (LK, train1 dev) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution mode:** subagent-driven-development for Tasks 1–2 (code). Tasks 3–4 are done by the Orchestrator (smoke run and the full run are long jobs under research-orchestrator:long-job; then the decision rule, results-critique and the outcome note under claim-audit).

**Step 4 answers (research-cycle):** the plan evaluates no gate (D22 has none; the owner's Goal 16 decision rule is applied in Task 4); it runs long jobs; it has 4 tasks; it changes results text (outcome note, Goal Note). Not lite mode. No parallel variants.

**Goal:** Build the per-sequence carried-box error table and the DP oracle schedule, let `run_schedules` run a given call list, run LK fixed stride 8/12/16 (all phases) and the oracle at 1 in 8/12/16 on the 20 DanceTrack train1 sequences (A and B), and report fixed stride vs oracle HOTA with paired bootstrap CIs.

**Architecture:**
- `sdb/oracle.py` (new): `carry_table`, `dp_schedule`, `errors_from_rows`, `call_cap`, and a CLI that writes, per sequence, the table and the oracle schedules for all budgets, and asserts validity checks 1–3 of the Design Note.
- `sdb/run_schedules.py`: schedules `oracle8`, `oracle12`, `oracle16` (phase −1) that call exactly the frames listed for that sequence and budget in `--oracle-calls <json>`.
- `sdb/oracle_report.py` (new): reads the stride CSV and the oracle CSV, prints the table and the decision line, writes `results/d22_table.csv`.
- `scripts/d22_oracle.sh` (new): oracle pass A, B (byte-identical), stride arms A, B, oracle arms A, B; smoke mode.

**Tech Stack:** Python 3.12 venv (`.venv`), numpy, OpenCV LK (`sdb/track.py`), vendored TrackEval via `sdb.evaluate`, pytest.

**Spec:** research/designs/2026-12-07-d22-call-timing-oracle.md (OC-165..OC-168 in research/decisions-log.md). Goal: research/goal-16-call-timing-oracle.md. Decision rule: Ledger 2026-12-07 · Ruling · Goal 16 decision rule.

## Global Constraints

- Data: the 20 sequences of `data/dancetrack/train1` with cache `runs/dets/train1` (dev only). No other split is read. DanceTrack val, train2, SportsMOT and MOT17 are never touched.
- Implementers run nothing on the 20 real sequences except the smoke command given in Task 2 (one sequence, `runs/scratch`), and read no metric from it.
- `sdb/track.py` is not modified. The oracle uses `flow_box`, `load_gray`, `FLOW_SCALE`, `DET_SCORE` from it and `box_error`, `load_gt` from `sdb/policy.py`.
- Oracle settings: G = 64 table columns; budgets k ∈ {8, 12, 16}; gap cap G_k = 4k; call cap N_k = 1 + (n − 1)//k; at most N_k calls; frame 1 always called; every gap between consecutive calls and from the last call to frame n + 1 ≤ G_k.
- Existing outputs of `run_schedules` for every existing schedule and tracker stay byte-identical (full test suite passes).
- Every run: ≤ 4 workers, `taskset -c 0-6,8-11`, passes one at a time, A and B byte-identical (`scripts/ab_check.sh`).
- Statistics: paired bootstrap over sequences, 10,000 resamples, `np.random.default_rng(20261207)`, percentile 2.5 / 97.5 of resampled means.
- Commit messages carry no co-author trailer.

## Review Focus

- A sequence whose last frames have no GT (box_error 0) or frames with GT and no detection ≥ 0.5 (error 1): table and DP must still be exact (test in Task 1: synthetic sequence with an empty-detection frame).
- n not a multiple of k and n < G_k (short sequence: a single call may cover it): DP returns `[1]` when that is optimal and feasible (Task 1).
- A sequence where every extra call raises the error: DP returns fewer than N_k calls (Task 1, hand-built table).
- `--schedules oracle12` without `--oracle-calls`, or a JSON missing the sequence or budget: `run_schedules` exits non-zero before any job (Task 1).
- Resume after a crash keeps a different `--oracle-calls` file from being mixed in: the file's sha256 enters the run fingerprint (Task 1).

---

### Task 1: oracle module and oracle schedules in run_schedules

**Files:**
- Create: `sdb/oracle.py`, `tests/test_oracle.py`
- Modify: `sdb/run_schedules.py` (schedule choices, `phases_of`, `_job`, fingerprint, meta), `tests/test_run_schedules.py`

**Interfaces:**
- Produces:
  - `call_cap(n: int, k: int) -> int` = 1 + (n − 1)//k.
  - `carry_table(frame_files: list[Path], dets: dict, gt: dict[int, np.ndarray], G: int = 64) -> np.ndarray`: float64 array (n, G); `T[a−1, d]` = `box_error(gt.get(a+d, empty), boxes)` where boxes are frame a's detections with score ≥ `DET_SCORE` moved by `flow_box` from frame a to a+d one frame at a time (d = 0: the detections themselves); `NaN` where a + d > n. Grey frames loaded once per call with `load_gray`.
  - `dp_schedule(T: np.ndarray, n_max: int, gmax: int) -> list[int]`: 1-based sorted call frames, `[0] == 1`, length ≤ n_max, gaps ≤ gmax (tail to n + 1 included), minimising Σ_t T[a(t)−1, t−a(t)]; ties: fewest calls, then at each backtracking step the first argmin (earliest previous call). `ValueError` if infeasible (n_max · gmax < n) or gmax > T.shape[1].
  - `total_error(T: np.ndarray, calls: list[int]) -> float`.
  - `errors_from_rows(rows, gt: dict, n: int) -> np.ndarray`: per-frame `box_error` of the boxes in `run_sequence` rows (frame, id, x, y, w, h, conf) → (n,).
  - CLI `python -m sdb.oracle --data DIR --dets DIR --seqs S... --out-dir DIR --gmax 64 --budgets 8 12 16 --workers N`: per sequence writes `<out-dir>/<seq>.table.npy`; writes `<out-dir>/schedules.json` as `{"8": {seq: [frames]}, "12": {...}, "16": {...}}` (sorted keys, `json.dumps(..., sort_keys=True)`) and `<out-dir>/summary.csv` (columns `seq,k,n,n_max,calls,oracle_err,stride_p0_err`, sorted by seq then k). Before writing, it asserts per sequence: check 1 (for stride 12 phase 0 and the k = 12 oracle schedule, `errors_from_rows(run_sequence(...)[0], gt, n)` equals the table lookup within 1e-6 on every frame), check 2 (`oracle_err ≤ stride_p0_err + 1e-9` for each k), check 3 (cap, frame 1, gaps). Any failure: non-zero exit, nothing written.
  - `run_schedules --schedules oracle8|oracle12|oracle16 --oracle-calls PATH`: phase −1; schedule calls exactly `calls[str(k)][seq]` (frame 1 is called by `run_sequence` anyway; assert it is in the list). `calls` column of the CSV equals the list length. Missing `--oracle-calls`, missing sequence or budget: exit 2 before any job. The file's sha256 goes into the fingerprint and the meta (`oracle_calls_sha256`).

- [ ] **Step 1: failing tests** in `tests/test_oracle.py`:
  - `test_call_cap`: `call_cap(403, 12) == 34`, `call_cap(13, 12) == 2`, `call_cap(12, 12) == 1`.
  - `test_dp_matches_brute_force`: for 30 random tables (rng 0, n in 5..14, G = 6, entries uniform [0, 1)) and n_max in {1, 2, 3}, gmax in {4, 6}: when feasible, `total_error(T, dp_schedule(T, n_max, gmax))` equals the minimum over all call sets by enumeration (within 1e-12) and the returned list satisfies cap, frame 1 and gaps; infeasible raises `ValueError`.
  - `test_dp_fewer_calls`: a table where any call after frame 1 costs more (T[0, :] = 0, other rows 1) returns `[1]` with n_max 3, gmax ≥ n.
  - `test_dp_tie_earliest`: constant table → returns the fewest calls feasible, each placed at the earliest frame the first-argmin rule gives (assert the exact list for n = 10, n_max = 3, gmax = 4: compute by hand in the test).
  - `test_table_matches_tracker` (uses `make_dataset` from conftest; add a frame with no detections and a frame with no GT to one copy): for stride 3 phase 0 and phase 1 on the synthetic sequence, `errors_from_rows(run_sequence(files, dets, stride_schedule(3, p))[0], gt, n)` equals `T[a(t)−1, t−a(t)]` within 1e-6 for every t.
  - `test_cli_writes_and_asserts` (tmp dataset, 2 sequences, `--gmax 8 --budgets 2 3`): files exist, `schedules.json` keys `["2", "3"]`, summary row count 4, `oracle_err <= stride_p0_err`.
  In `tests/test_run_schedules.py`:
  - `test_oracle_schedule_calls_exact_frames`: a JSON with `{"12": {"seq01": [1, 5, 20]}}` → CSV row `schedule=oracle12, phase=-1, calls=3`.
  - `test_oracle_requires_calls_file` and `test_oracle_missing_seq`: exit code 2, no CSV.
  - `test_oracle_fingerprint_has_calls_sha`: meta has `oracle_calls_sha256` equal to the file's sha256.
- [ ] **Step 2:** run `.venv/bin/python -m pytest tests/test_oracle.py tests/test_run_schedules.py -q`; expected: the new tests fail (import or assertion), old ones pass.
- [ ] **Step 3:** implement `sdb/oracle.py` and the run_schedules changes. DP (vectorise over a for each j):
  ```
  S[a][g] = sum_{d<g} T[a-1, d]            # cost of frames a..a+g-1 served by call a
  V[1][c] = S[1][c-1]   if c-1 <= gmax    # c = next call frame or n+1
  V[j][c] = min_{a in [max(j, c-gmax), c-1]} V[j-1][a] + S[a][c-a]
  answer: j* = first argmin_{j<=n_max} V[j][n+1]; backtrack with first argmin over a
  ```
  The CLI runs sequences in a `multiprocessing` pool of `--workers` (spawn context, as `run_schedules`), with `cv2.setNumThreads(1)` in each worker; results gathered and written in sorted order so output bytes do not depend on scheduling.
- [ ] **Step 4:** run `.venv/bin/python -m pytest -q` (whole suite); expected: all pass.
- [ ] **Step 5:** commit `sdb/oracle.py sdb/run_schedules.py tests/test_oracle.py tests/test_run_schedules.py` ("D22: segment-DP oracle table and schedules; oracle schedules in run_schedules").

### Task 2: report module and run script

**Files:**
- Create: `sdb/oracle_report.py`, `scripts/d22_oracle.sh`, `tests/test_oracle_report.py`, `tests/test_d22_scripts.py`

**Interfaces:**
- Consumes: CSV format of `run_schedules` (columns `schedule,phase,seq,calls,frames,HOTA,DetA,AssA,MOTA,IDF1,IDSW,config_sha256`); `schedules.json` and `summary.csv` from Task 1.
- Produces:
  - `paired_ci(d: np.ndarray, seed: int = 20261207, n_boot: int = 10000) -> tuple[float, float, float]`: (mean, lo, hi), resampling indices with `rng.integers(0, len(d), (n_boot, len(d)))`.
  - `table(stride_csv: Path, oracle_csv: Path, summary_csv: Path) -> list[dict]`: one dict per k ∈ (8, 12, 16) with keys `k, n_seq, stride_hota, best_phase_hota, oracle_hota, gain, gain_lo, gain_hi, best_gain, best_lo, best_hi, stride_calls, oracle_calls, stride_deta, oracle_deta, stride_assa, oracle_assa, stride_idsw, oracle_idsw, stride_err, oracle_err`. Per sequence the stride value is the mean over its k phases (asserts exactly k phases and the same 20 sequences in both files); best phase = max HOTA over phases; gains per sequence then `paired_ci`. `stride_err` is the mean over sequences of stride phase-0 error from summary.csv (labelled so).
  - `decision(row12: dict) -> str`: `"reopen"` if `gain_lo >= 1.0`, `"close"` if `gain_hi < 1.0`, else `"inconclusive"`.
  - CLI `python -m sdb.oracle_report STRIDE_CSV ORACLE_CSV SUMMARY_CSV --out results/d22_table.csv`: writes the table CSV (full precision), prints each row and last the line `decision@1in12: <word> gain=<mean> CI=[<lo>, <hi>]`.
  - `scripts/d22_oracle.sh`: guard: `research/LEDGER.md` has a heading `Direction-opened · D22:` and `sdb/`, `configs/` are clean (as d20_train2.sh). Sequences = sorted listing of `data/dancetrack/train1` (must be 20); cache sha256 checked before any run with `sha256sum -c --quiet data_manifest/d22_train1_dets.sha256` (20 lines `<sha256>  runs/dets/train1/<seq>.npz`, recorded by the Orchestrator 2026-12-07; the 15 non-dev lines equal those in data_manifest/README.md; the 5 dev sequences had no line there). In smoke mode only the dancetrack0027 line is checked. Passes in order:
    1. `oracle_A`: `sdb.oracle --out-dir runs/d22/oracle_A`; `oracle_B` to `runs/d22/check/oracle_B`; `diff -r` (exit 3 on difference). `runs/d22/oracle_A/summary.csv` copied to `results/d22_oracle_summary.csv` and `schedules.json` to `results/d22_oracle_schedules.json`.
    2. `stride_A` / `stride_B`: `--tracker lk --dets runs/dets/train1 --schedules stride8 stride12 stride16` → `results/d22_stride_dev.csv` (720 rows), B in `runs/d22/check/`; `ab_check.sh` with run dirs.
    3. `oracle_arms_A` / `_B`: `--schedules oracle8 oracle12 oracle16 --oracle-calls results/d22_oracle_schedules.json` → `results/d22_oracle_dev.csv` (60 rows); `ab_check.sh`.
    Then prints sha256sum of the three results files. ≤ 4 workers, `taskset -c 0-6,8-11`, `.venv/bin/python -X faulthandler`, logs `runs/d22/*.log`. `D22_RESUME=1` resumes passes 2–3 as d20 (pass 1 reruns whole). `D22_SMOKE=1`: sequences `dancetrack0027` only, all output under `runs/scratch/d22_smoke/` (results files too), row counts 36 and 3; the guard still applies. No metric is printed by the script.
- [ ] **Step 1: failing tests:** `tests/test_oracle_report.py`: `paired_ci` on `d = np.arange(20.)` equals a direct numpy recomputation with seed 20261207; `table` on hand-built CSVs (2 sequences, k phases each, made-up HOTA) returns the hand-computed stride mean, best phase and gain; wrong phase count or sequence set raises `ValueError`; `decision` on (lo 1.0 → reopen), (hi 0.99 → close), (lo 0.5, hi 1.5 → inconclusive). `tests/test_d22_scripts.py` (static, as test_d20_scripts.py): guard literals, `sha256sum -c` before the first `sdb.oracle` or `run_schedules`, pass order, row counts 720/60 and 36/3, `--workers 4`, `taskset`, only `D22_RESUME` and `D22_SMOKE` as override variables.
- [ ] **Step 2:** run them; expected FAIL.
- [ ] **Step 3:** implement.
- [ ] **Step 4:** whole suite passes; then the smoke command `D22_SMOKE=1 scripts/d22_oracle.sh` runs to the end (exit 0) — report wall time only, read no metric.
- [ ] **Step 5:** commit ("D22: oracle report and run script").

### Task 3 (Orchestrator): smoke with peak memory, then the full run

- [ ] `D22_SMOKE=1 /usr/bin/time -v scripts/d22_oracle.sh`: record peak RSS and wall in research/process-log.md; project full wall time (frames ratio 21,719 / 403, two passes each). Over 6 h: stop for the owner (OC-166).
- [ ] Full run `scripts/d22_oracle.sh` in the background under long-job (done = exit 0 + row counts + A == B lines); crashes logged as lost compute; resume with `D22_RESUME=1`.
- [ ] Commit results CSVs, summary, schedules JSON and meta files with the sha256 lines in the commit message (large tables stay in runs/, git-ignored; their location and sha256 of `schedules.json` recorded in `results/README.md`).

### Task 4 (Orchestrator): decision, critique, outcome

- [ ] `python -m sdb.oracle_report results/d22_stride_dev.csv results/d22_oracle_dev.csv results/d22_oracle_summary.csv --out results/d22_table.csv`; recomputation by a separate agent from the raw CSVs (practice 8) must agree before the decision line is recorded.
- [ ] results-critique (fresh subagent); Ledger Ruling with the critique.
- [ ] Outcome note `research/designs/2026-12-07-d22-call-timing-oracle.outcome.md` (table, decision, named-risk check: AssA/IDSW), claim-audit, `claim-audit: … — clear|blocking` Ruling(s).
- [ ] Owner's Ruling on the call-timing line (reopen / close / inconclusive → owner), `Direction-closed · D22: …`, `Goal-closed · Goal 16: …`, Goal Note status, process-log.
