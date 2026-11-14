# D10 Ambiguity-Gated Light Carrier (SportsMOT) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution mode:** subagent-driven-development for Task 1 (code). Tasks 2–4 are done by the Orchestrator: caches, base, attempts and val are long jobs; then the gate evaluation and the results text.

**Step 4 answers (research-cycle):** the plan evaluates gates (G-0018, G-0019), runs long jobs, has 4 tasks and changes results text, so it is not lite mode. Long jobs follow research-orchestrator:long-job. There are no parallel variants.

**Goal:** Cache both detectors on SportsMOT train. Build the dev base (LK stride 8 and 12, D9 unchanged). Iterate the ambiguity-gated light carrier at stride 12 on the 45 train sequences (≤ 10 attempts) under the owner's pin rule. If an attempt is pinned, evaluate G-0018 and G-0019 once on SportsMOT val.

**Architecture:**
- `sdb/track.py`: `parse_light_config` accepts an optional key `amb_iou`. `snap_boxes` gains `amb_iou: float | None = None`; None gives D9 behaviour, byte-identical. It returns the boxes and, through an optional stats dict, the counts of Hungarian pairs and vetoed pairs.
- `sdb/run_schedules.py --tracker light` passes `amb_iou` through.
- `sdb/gate_stats.py` gains three modes:
  - `proxy-d10 BASE ATTEMPT` (seed 20261110): prints the bootstrap lower bound, the t lower bound, the minimum leave-one-out lower bound with its sequence, and the mean IDSW difference, then `pin_ok True|False` last;
  - `G-0018 CAND LK`;
  - `G-0019 CAND LK`.
- New scripts: `scripts/d10_caches.sh SPLIT`, `scripts/d10_base.sh`, `scripts/d10_attempt.sh NN`, `scripts/d10_val.sh CONFIG`, and the configs `configs/d10_attempt01.json` and `configs/d10_d9ref.json`.

**Tech Stack:** as D9.

**Spec:** research/designs/2026-11-10-gated-light-carrier.md. Gates: research/gates/G-0018.toml, research/gates/G-0019.toml.

## Global Constraints

- Data: `data/sportsmot/train` (dev, 45 sequences, splits from the directory listing, sorted) and `data/sportsmot/val` (gate, 45). Val: no cache, run or GT read before the pin Ruling naming G-0018 and G-0019. Before the pin, only its file and seqinfo check is allowed (OC-091).
- Caches: expensive in `runs/dets/sportsmot_<split>` (B in `_check`), light in `runs/dets_light/sportsmot_<split>` (B in `_check`). Both are computed twice and compared with `sdb.compare_dets` (box 0.01 px, score 1e-4).
- Light config keys: as D9, plus the optional `amb_iou` (0 < x ≤ 1). Attempt 01: light, mobilenet_v3_large_fpn, light_score 0.5, snap_iou 0.5, replace, amb_iou 0.3. `configs/d10_d9ref.json` is the D9 config without `amb_iou`.
- Ambiguity veto (OC-090): one state per frame, the boxes after LK and before any snap. Hungarian pairs (i, j) with IoU ≥ snap_iou are vetoed if any other track i' has IoU(i', j) ≥ amb_iou, or any other score-filtered light box j' has IoU(i, j') ≥ amb_iou. "Tracks" means all tracks, misses included.
- Dev base `results/d10_dev_base.csv`: LK stride8 + stride12. `results/d10_dev_d9ref.csv`: light stride12 with d10_d9ref. Both A/B, ≤ 4 workers, 1 thread per worker.
- Attempt: light stride12 (12 phases), 45 sequences, A/B → `results/d10_dev_attemptNN.csv`. Pin check: `gate_stats proxy-d10 results/d10_dev_base.csv results/d10_dev_attemptNN.csv` prints `pin_ok True` last. N = 10. Iteration log: `research/designs/2026-11-10-gated-light-carrier.iterations.md`.
- Val run (OC-093): two files from one script at one commit, each A/B. `results/d10_val_gate.csv` holds the candidate, light stride12, 12 phases. `results/d10_val_lk.csv` holds LK stride8, 8 phases.
- `proxy-d10` definitions, with d = per-sequence (attempt stride12 12-phase mean HOTA − base stride8 8-phase mean HOTA) over the sequences common to both files (they must be equal, else exit 1):
  - boot = 2.5th percentile of 10,000 resampled means with `default_rng(20261110).integers(0, n, (10000, n))`;
  - t = mean − scipy.stats.t.ppf(0.975, n − 1) · std(ddof=1) / √n;
  - loo = min over k of boot computed on d without k (same seed, n − 1);
  - idsw = mean of (attempt 12-phase mean IDSW − base 8-phase mean IDSW);
  - pin_ok = boot > −1 and t > −1 and loo > −1 and idsw ≤ 0.

## Review Focus

- `snap_boxes(..., amb_iou=None)` equals the D9 function on random inputs (test); the D9 golden output for `carrier="light"` with `configs/d9_attempt01.json`-style cfg is unchanged (test).
- Two tracks overlapping one light box (IoU ≥ amb_iou with both): neither is snapped (test). One track with two overlapping light boxes: not snapped (test).
- A pair vetoed at frame t uses the pre-snap boxes: the order of tracks does not change the output (test with permuted tracks).
- `proxy-d10` on hand-built files: each of the four statistics equals its formula; pin_ok False if any one fails (tests, one per condition).
- `G-0018` / `G-0019` on hand-built files equal the gate formulas; −1e9 / +1e9 when a sequence misses a phase in either file (tests).
- TrackEval reads SportsMOT gt.txt (comma-space): GT copied as a tracker file for one train sequence gives HOTA 100 (smoke, not a unit test).

---

### Task 1: amb_iou veto, proxy-d10, G-0018/G-0019 modes, scripts

**Files:** Modify `sdb/track.py`, `sdb/run_schedules.py`, `sdb/gate_stats.py`. Create `scripts/d10_caches.sh`, `scripts/d10_base.sh`, `scripts/d10_attempt.sh`, `scripts/d10_val.sh`, `configs/d10_attempt01.json`, `configs/d10_d9ref.json`. Test `tests/test_track.py`, `tests/test_run_schedules.py`, `tests/test_gate_stats.py`.

**Interfaces:**
- `snap_boxes(track_boxes, light_boxes, snap_iou, snap, amb_iou=None, stats=None) -> np.ndarray`. If `stats` is a dict, `stats["pairs"]` and `stats["vetoed"]` are incremented.
- `run_sequence(..., carrier="light", light_dets=..., carrier_cfg=..., timing=None)`. When `timing` is a dict, it accumulates `snap_pairs` and `snap_vetoed` totals. The runner writes them per job into `<out>.timing.json` for `--tracker light`, as the D3–D6 timing files do.
- Scripts are modelled on the D9 scripts. `d10_caches.sh SPLIT` runs `sdb.detect` (R50, default model) and `--model mobilenet_v3_large_fpn`, A and B, compares both and prints the sha256 lists. The sequence list is `ls data/sportsmot/<SPLIT>` sorted. `d10_val.sh` refuses to run unless `research/LEDGER.md` contains a line starting `## ` with "pinned for G-0018".

- [ ] Failing tests for the Review Focus lines (all except the smoke) and config parsing (amb_iou out of range, D9 config still valid); RED.
- [ ] Implement. Smoke 1: TrackEval HOTA 100 for GT-as-tracker on one SportsMOT train sequence (via `sdb.evaluate`). Smoke 2: both caches for one train sequence `--limit 40` twice into `runs/scratch/`, compare; `run_sequence(carrier="light")` with amb_iou 0.3 on those 40 frames, report the veto share. Stop: no long job.
- [ ] Full suite PASS; commit.

### Task 2: caches and dev base (Orchestrator, long jobs)
- [ ] `scripts/d10_caches.sh train`. Record the sha256 values and the ms per frame in data_manifest. Then `scripts/d10_base.sh` (LK base and D9 reference, A/B). Commit.

### Task 3: dev iteration (Orchestrator)
- [ ] `scripts/d10_attempt.sh NN`. Log the four proxy statistics and pin_ok, the veto share, and DetA/AssA/IDSW/MOTA against LK stride 8, LK stride 12 and the D9 reference.

### Task 4: val gates (Orchestrator)
- [ ] After the pin Ruling: `scripts/d10_caches.sh val`, then `scripts/d10_val.sh configs/d10_attemptNN.json`. Evaluate G-0018 and G-0019 once each with a blind recompute. Then results-critique, claim audit and the outcome note.
