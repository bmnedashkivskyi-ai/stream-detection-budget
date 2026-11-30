# D16 Single-Object Tracker per Track as the Carrier (dev SportsMOT, gates MOT17) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution mode:** subagent-driven-development for Tasks 1 and 2 (code). Tasks 3–5 are done by the Orchestrator: the MOT17 set-up, the dev attempts and the MOT17 gate run are long jobs; then the gate evaluation and the results text.

**Step 4 answers (research-cycle):** the plan evaluates gates (G-0035, G-0036, G-0037); it runs long jobs (research-orchestrator:long-job); it has 5 tasks; it changes results text. So it is not lite mode. There are no parallel variants (attempts run one at a time).

**Goal:** Add carrier "sot" (one OpenCV single-object tracker per track), prepare MOT17 train as gate data, run up to 3 dev attempts on the 45 SportsMOT train sequences under the pin rule against results/d15_dev_d10.csv, and, if one is pinned, evaluate G-0035, G-0036 and G-0037 once on MOT17 train.

**Architecture:**
- `sdb/track.py` `run_sequence(carrier="sot")`: per track one cv2.TrackerVit or cv2.TrackerNano (DNN backend OpenCV, target CPU). At a call: matched and new tracks get a fresh tracker `init` on the full-resolution BGR frame with the detection box; unmatched tracks keep theirs. On every frame t ≥ 2, before the schedule, every track (misses included) updates on the BGR frame; the box (x, y, w, h → x1, y1, x2, y2, float32) is taken if the update succeeds and its tracking score ≥ min_score; otherwise the box stays and the tracker is re-initialised on it (OC-129). conf = tracking score (rejected: last conf kept). `parse_sot_config(path) -> (dict, sha256)`: keys exactly `carrier` ("sot"), `model` ("vit" | "nano"), `min_score` (float, not bool, 0 ≤ x < 1); model files at fixed paths under `data/models/sot/` with pinned sha256 (Design Note Grounding), checked when the config is parsed and again before a run. Timing keys `sot_updates`, `sot_kept`, `sot_inits`. Other carriers unchanged.
- `sdb/run_schedules.py`: `--tracker sot` needs `--carrier-config`, no `--light-dets`; meta `tracker` "sot", `carrier_config_sha256`, `sot_model_sha256` (dict file → sha); timing keys summed.
- `sdb/gate_stats.py`: modes `G-0035`, `G-0036`, `G-0037` (`CAND BASE`; 7 MOT17 sequences, 12-phase means, mean difference, sentinels) and `proxy-d16 BASE CAND` (45 SportsMOT train sequences: `hota_ci_lower` with seed 20261125, 10,000 resamples, `numpy.random.default_rng(seed).integers(0, 45, size=(10000, 45))`, `numpy.percentile(m, 2.5)`; `mota_mean`; `idsw_mean`; `pin_ok` last).
- Scripts: `scripts/mot17_prepare.sh` (unzip, three-copy sha256 check, layout), `scripts/d16_caches.sh` (MOT17 caches, A and B, compare_dets; copy of d10_caches.sh for `data/mot17/train`), `scripts/d16_attempt.sh NN`, `scripts/d16_pin_guard.sh` (`pin_guard16 LEDGER CONFIG ATTEMPT_CSV`), `scripts/d16_mot17.sh NN`.
- Config `configs/d16_attempt01.json`: `{"carrier": "sot", "model": "vit", "min_score": 0.0}`.

**Tech Stack:** as D15 (Python 3, numpy, OpenCV 4.10 with TrackerVit/TrackerNano, TrackEval, bash).

**Spec:** research/designs/2026-11-25-sot-carrier.md (with research/decisions-log.md OC-120..OC-130). Gates: research/gates/G-0035.toml, G-0036.toml, G-0037.toml.

## Global Constraints

- Dev: `data/sportsmot/train` (45 sequences, `ls | LC_ALL=C sort`), cache `runs/dets/sportsmot_train`. Dev base: `results/d15_dev_d10.csv` (not re-run, OC-123).
- Gate data: MOT17 train, sequences MOT17-02, MOT17-04, MOT17-05, MOT17-09, MOT17-10, MOT17-11, MOT17-13, laid out as `data/mot17/train/MOT17-NN/{img1, gt/gt.txt, seqinfo.ini}` from the FRCNN copy of `data/raw/mot17/MOT17.zip` after the img1 files of the DPM, FRCNN and SDP copies are checked equal by sha256 (gt.txt also equal); caches `runs/dets/mot17_train`, `runs/dets_light/mot17_train`, each computed twice and matched by `sdb.compare_dets`; checksums in `data_manifest/README.md`. No tracker runs on MOT17 before the pin Ruling naming G-0035.
- Every run: stride12 only, 12 phases, `--workers 4`, `taskset -c 0-6,8-11`, A and B with CSV and tracker files A == B (`scripts/ab_check.sh`), resumable with `D16_RESUME=1` (as D15). One run at a time; the MOT17 set-up runs before attempt 01 (OC-128).
- Dev attempt (`scripts/d16_attempt.sh NN`): refuses on a dirty `sdb/`; `--tracker sot --carrier-config configs/d16_attemptNN.json` → `results/d16_dev_attemptNN.csv` (B in `runs/d16_dev/check/`); meta tracker "sot", config sha, dets_sha256 equal to the dev base's; then `gate_stats proxy-d16 results/d15_dev_d10.csv results/d16_dev_attemptNN.csv`.
- `proxy-d16 BASE CAND` prints `hota_ci_lower <v>`, `mota_mean <v>`, `idsw_mean <v>`, then `pin_ok True|False` last; pin_ok = hota_ci_lower > 0 and mota_mean > 0 and idsw_mean ≤ 0; invalid files (not exactly 12 stride12 rows for the same 45 sequences) → −1e9, −1e9, +1e9 and pin_ok False.
- Gates: G-0035 > 0, G-0036 > 0, G-0037 ≤ 0, on `results/d16_mot17_sot.csv` (CAND) and `results/d16_mot17_d10.csv` (BASE), exactly the 7 sequences above with 12 stride12 rows each, else −1e9 / −1e9 / +1e9. Mean of per-sequence 12-phase mean differences, sequences sorted by name.
- Pin guard `pin_guard16 LEDGER CONFIG ATTEMPT_CSV`: as `pin_guard15` with the heading `^## .* · Ruling · .*pinned for G-0035`, exactly one such entry; it quotes CONFIG's sha256 and the attempt meta's `git_commit`; meta `carrier_config_sha256` equals CONFIG's sha256; `git diff --quiet <commit> HEAD -- sdb ':(exclude)sdb/gate_stats.py'`. Exit 0, 2 (missing file) or 5.
- MOT17 run (`scripts/d16_mot17.sh NN`): guard with `research/LEDGER.md`, `configs/d16_attemptNN.json`, `results/d16_dev_attemptNN.csv` as literals; refuse on a dirty `sdb scripts configs`; check the MOT17 cache sha256 against `data_manifest/README.md` before any run; arms in order d10_A, d10_B (`--tracker light --carrier-config configs/d10_attempt01.json --light-dets runs/dets_light/mot17_train` → `results/d16_mot17_d10.csv`), sot_A, sot_B (→ `results/d16_mot17_sot.csv`); metas checked (trackers, config shas, dets_sha256 equal across the four); ab_check for both arms. Prints no metric value.
- Determinism (OC-127): the Task 1 smoke runs one train sequence, phase 0, twice with attempt 01 and requires identical tracker files; a difference stops the plan for the owner's Ruling after only backend/target/thread settings were tried.

## Review Focus

- "lk", "light", "lkb", "lightb" outputs unchanged: existing golden tests pass, plus one train sequence's `--tracker light` (D10 config) tracker file byte-identical to HEAD before the change (smoke, recorded in the report).
- "sot" on a synthetic sequence (frames written to tmp_path, a textured square moving 3 px per frame, one detection at frame 1 and at the call frames): the track follows the square within 3 px at the last frame; with `min_score` 0.99 the box stays at its init position and `sot_inits` counts one re-init per rejected update (tests).
- `parse_sot_config`: missing or unknown key, `carrier` other than "sot", model other than vit/nano, min_score 1.0, −0.1 or a bool, a model file with a different sha256 → error; attempt 01 valid (tests).
- `proxy-d16` and G-0035..G-0037 on hand-built files equal direct numpy computations (seed 20261125 for proxy-d16; no resampling for the gates); a stride8 row is ignored; one missing phase, an eighth sequence or a different set → sentinels and pin_ok False (tests).
- Pin guard: pass; no heading; two headings; sha not quoted; commit not quoted; meta config sha differs; `sdb/track.py` changed after the commit → refused; only `sdb/gate_stats.py` changed → accepted (fixture repo tests). Static test: `d16_mot17.sh` passes the three literals and has no `${D16_LEDGER` or similar override; `mot17_prepare.sh` exits non-zero when one copy's img1 differs (fixture zip).

---

### Task 1: carrier "sot", config, run_schedules

**Files:** modify `sdb/track.py`, `sdb/run_schedules.py`; create `configs/d16_attempt01.json`; tests in `tests/test_track.py`, `tests/test_run_schedules.py`.

**Interfaces:** `parse_sot_config(path: Path) -> tuple[dict, str]`; `run_sequence(..., carrier="sot", carrier_cfg=cfg, timing=t)`; `python -m sdb.run_schedules --tracker sot --carrier-config configs/d16_attempt01.json`.

- [ ] Failing tests first (RED shown): Review Focus lines 1–3.
- [ ] Implement.
- [ ] Smoke (not a long job, train only, scratch runs dir, never committed): before and after the change, `--tracker light` (configs/d10_attempt01.json) on the first sorted train sequence, phase 0: byte-identical. `--tracker sot` with attempt 01 on the same sequence, phase 0, twice: identical tracker files (OC-127), and on the largest train sequence, phase 0: exit 0; report the sot counters and the wall time per frame, no metric values. Report the exact Task 4 command.
- [ ] Full suite PASS; commit.

### Task 2: gate modes, scripts

**Files:** modify `sdb/gate_stats.py`; create `scripts/mot17_prepare.sh`, `scripts/d16_caches.sh`, `scripts/d16_attempt.sh`, `scripts/d16_pin_guard.sh`, `scripts/d16_mot17.sh`; tests in `tests/test_gate_stats.py`, new `tests/test_d16_scripts.py`.

**Interfaces:** `python -m sdb.gate_stats G-0035 CAND BASE` (also G-0036, G-0037) prints `repr(value)` last; `python -m sdb.gate_stats proxy-d16 BASE CAND`; bash `pin_guard16 LEDGER CONFIG ATTEMPT_CSV`; `scripts/mot17_prepare.sh` (reads `data/raw/mot17/MOT17.zip`, writes `data/mot17/train`); `scripts/d16_caches.sh` (no args).

- [ ] Failing tests first (RED shown): Review Focus lines 4–5.
- [ ] Implement (copies of the d15/d10 patterns).
- [ ] Full suite PASS; commit. Report the exact Task 3 and 5 commands.

### Task 3: MOT17 set-up (Orchestrator)
- [ ] `scripts/mot17_prepare.sh` then `scripts/d16_caches.sh` (long job). Done = exit 0, 7 sequences, three-copy check passed, both caches A == B within tolerances; record sha256 of the archive, of each sequence's gt.txt and of the cache files in `data_manifest/README.md`; commit.

### Task 4: dev attempts (Orchestrator, long jobs)
- [ ] `scripts/d16_attempt.sh 01`; log in `research/designs/2026-11-25-sot-carrier.iterations.md`: the proxy values, pin_ok, sot_kept share, wall time, HOTA, DetA, AssA, MOTA, IDSW against the base (exploratory). Commit CSV and metas.
- [ ] pin_ok True: pin Ruling "D16: configs/d16_attemptNN.json pinned for G-0035, G-0036 and G-0037", quoting the config sha256 and the attempt meta's git_commit; commit. Else attempt 02, then 03 (one of model, min_score changed; value and reason in the iteration log and an OC before the run). After 3 without pin_ok: `Direction-closed` negative, `Concept-review` for Goal 11, stop.
- [ ] Past 2026-12-05 with runs unfinished: stop, ask the owner (OC-126).

### Task 5: MOT17 gates (Orchestrator)
- [ ] After the pin Ruling: `scripts/d16_mot17.sh NN` (long job). Done = exit 0, 84 + 84 rows (7 × 12), A == B, metas checked. Commit.
- [ ] `gate_check.py check`; evaluate G-0035, G-0036 and G-0037 once each with a blind recompute; `[result]` via `gate_check.py evaluate`; `Gate-evaluated` entries.
- [ ] Results-critique, outcome note (CIs, DetA, AssA and per-sequence differences reported), claim audit, `Direction-closed`, Goal 11 `Concept-review` (K = 1).
