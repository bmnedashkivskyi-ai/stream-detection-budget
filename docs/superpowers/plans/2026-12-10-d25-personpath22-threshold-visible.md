# D25 Light Threshold and Visible Boxes on PersonPath22 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution mode:** subagent-driven-development for Tasks 1–3 (code); Tasks 4–6 by the Orchestrator (data preparation, dev pin, gate commits, long GPU/CPU jobs under research-orchestrator:long-job, gate evaluation).

**Step 4 answers (research-cycle):** evaluates gates G-0056..G-0058 (committed after the pin and the gate-video manifest, before any cache or run on the 40 gate videos); runs long jobs; 6 tasks; changes results text. Not lite mode. One dev series of 5 thresholds (no parallel variants beyond it).

**Goal:** Pin D10's light threshold on 20 PersonPath22 dev videos, then gate D10 against LK stride 8 on 40 new videos against amodal and visible key-frame boxes, plus the pinned threshold against 0.5.

**Architecture:** Reuse D24 code: `sdb.personpath prepare` gains visible key-frame GT; a new `sdb.rescore` scores an existing run dir against another GT tree (no second tracking); new gate modes and two scripts copied from D24 with D25 constants. D24 code, results and gates stay untouched.

**Tech Stack:** Python 3.12, OpenCV, numpy, vendored TrackEval (`sdb.evaluate`), bash.

**Spec:** research/designs/2026-12-10-d25-personpath22-threshold-visible.md (OC-185..OC-188). Goal: research/goal-19-personpath22-threshold-visible.md.

## Global Constraints
- Sample order = D24's (`sdb.personpath.sample_order`, seed 20261209, 173 eligible). Dev = `prepare --start 40 --n 20` (positions 40–59; `--stop 60 --allow-fewer`: a skip is replaced only from positions below 60, and if they run out the dev set is smaller, exit 0, and the Orchestrator records it in the Ledger (OC-185)). Gate = `prepare --start 63 --n 40` (≤ 10 skips).
- Layout: dev frames `data/personpath22_d25dev/<uid>/…` + `keyframes.json`, amodal key-frame GT `data/personpath22_d25dev_kf`, visible `data/personpath22_d25dev_kfv`; gate the same with `personpath22_d25`, `_kf`, `_kfv`. Manifests: `data_manifest/d25_pp22_dev_videos.txt`, `d25_pp22_gate_videos.txt`, skips files `d25_pp22_{dev,gate}_skips.txt`. D24's `data/personpath22*` and `data_manifest/d24_*` are never written.
- Visible GT: `anno_visible.zip` entities converted by `convert_gt` (same class rules, same label checks, repeated id → skip the video), kept only on the amodal key frames, renumbered with the amodal key-frame list; dropped visible entities (frame not a key frame) counted per video into `<kfv-out>/dropped.json` ({uid: n}); a video with no visible JSON → exit 1.
- Thresholds: `configs/d25_light{03,04,06,07}.json` = `configs/d10_attempt01.json` with only `light_score` 0.3, 0.4, 0.6, 0.7; 0.5 is `configs/d10_attempt01.json` itself.
- RT-DETR at `--det-score 0.6` everywhere; caches `runs/dets_rtdetr/pp22_d25dev`, `runs/dets_light/pp22_d25dev`, `runs/dets_rtdetr/pp22_d25`, `runs/dets_light/pp22_d25` (B copies `…_check`), manifests `data_manifest/d25_pp22_{dev,gate}_{rtdetr,light}.sha256`.
- Gates (seed 20261210, 40 gate uids in name order, paired bootstrap as G-0053, `numpy.random.default_rng(20261210).integers(0, 40, (10000, 40))`, 2.5 percentile): G-0056 HOTA D10 s12 (pinned) − LK s8, amodal, > −1, sentinel −1e9; G-0057 same on the visible CSVs, > −1, sentinel −1e9; G-0058 HOTA D10 s12 (pinned) − D10 s12 (0.5), amodal, > 0, sentinel −1e9. Validity as G-0053 plus: the CSV's `eval_gt_sha256` equals the gate manifest's kf (amodal) or kfv (visible) lines; the D10 metas' carrier_config_sha256 = sha256 of the named config.
- Implementers run nothing on dev or gate videos; smoke only on sample-order positions 60–61 (as D24) under runs/scratch. ≤ 4 workers, `taskset -c 0-6,8-11`. No co-author trailer.

## Review Focus
- `prepare` without `--visible-zip`: byte-identical outputs to D24's behaviour (golden on the synthetic test fixture).
- Visible repeated id or unknown label in an otherwise valid video: skip / whole-run exit exactly as amodal.
- `rescore` on a run dir whose tracker file is missing for a (schedule, phase, seq) row of the source CSV: exit non-zero, no CSV written.
- `--stop 60` without `--allow-fewer`: a skip that would need position ≥ 60 → exit 1, nothing left behind; with it, a smaller set and exit 0.
- Gate modes: sentinel when a CSV is scored against the wrong GT tree (amodal CSV given to G-0057) or a D10 CSV has the wrong carrier config.

---

### Task 1: visible key-frame GT and a stop position in `prepare`
**Files:** modify `sdb/personpath.py`, `tests/test_personpath.py`.
**Produces:** `prepare` options `--visible-zip PATH`, `--kfv-out DIR` (both or neither), `--stop P` (positions ≥ P never used; default none), `--allow-fewer` (with --stop: fewer than N passing videos is success, the manifest lists them; without it, as before, exit 1). `visible_kf_rows(vis_entities, kf: list[int]) -> tuple[rows, dropped: int]`.
- [ ] Failing tests: `test_visible_rows_on_amodal_key_frames` (synthetic: amodal frames {1,5}, visible frames {1,5,7} → rows only on 1,5 renumbered 1,2, dropped 1); `test_visible_repeated_id_skips_video`; `test_visible_unknown_label_stops_run`; `test_without_visible_outputs_unchanged` (golden vs current output); `test_stop_position_limits_skips` (n=2 from start 0 with stop 2 and one skip → exit 1, no dirs); `test_allow_fewer_writes_smaller_set` (same with --allow-fewer → exit 0, manifest has 1 uid, skips file lists the skip); `test_visible_zip_without_kfv_out_is_usage_error`.
- [ ] Implement; full suite green; smoke `prepare --start 60 --n 1 --stop 61` with visible on runs/scratch; commit.

### Task 2: `sdb.rescore`
**Files:** create `sdb/rescore.py`, `tests/test_rescore.py`.
**Interfaces:** consumes `run_schedules.keyframe_rows`, `sdb.evaluate.evaluate`, the run dir layout `<runs>/<schedule>[_p<phase>]/<seq>.txt` and the CSV columns of run_schedules.
**Produces:** CLI `python -m sdb.rescore --src CSV --runs DIR --eval-frames JSON --eval-gt DIR --out CSV`: one output row per source row, same column order, schedule/phase/seq/calls/frames copied, metric columns recomputed on the key frames against `--eval-gt`; `<out>.meta.json` = source meta with `eval_gt_sha256` replaced by the new tree's, plus `rescored_from` (sha256 of the source CSV) and `tracker_files_sha256` ({"<dir>/<seq>": sha256}); refuses if the source meta's `eval_frames_sha256` differs from the given JSON's sha256 or a tracker file is missing (exit 2, nothing written).
- [ ] Failing tests: `test_rescore_against_same_gt_reproduces_source` (rescoring a small synthetic run against its own GT gives byte-identical metric columns), `test_rescore_other_gt_changes_metrics_only`, `test_missing_tracker_file_refuses`, `test_eval_frames_mismatch_refuses`, `test_meta_fields`.
- [ ] Implement; full suite; commit.

### Task 3: configs, gate modes, scripts
**Files:** create `configs/d25_light{03,04,06,07}.json`, `scripts/d25_dev.sh`, `scripts/d25_gate.sh`, `tests/test_d25_scripts.py`; modify `sdb/gate_stats.py`, `tests/test_gate_stats.py`.
**Produces:**
- gate_stats `pin-d25 CSV…` (the 5 dev D10 CSVs): prints per threshold the mean over dev videos of the 12-phase-mean HOTA and the pinned value (max; tie → nearest 0.5); `G-0056 CAND BASE --light-score T`, `G-0057 CAND BASE --light-score T`, `G-0058 CAND REF --light-score T` with D25 constants (seqs from `data_manifest/d25_pp22_gate_videos.txt` read at evaluation, keyframes sha from `data_manifest/d25_pp22_gate_gt.sha256`, kf/kfv tree shas from the same file); sentinels as Global Constraints.
- `scripts/d25_dev.sh`: as d24_pp22.sh minus gate guards (no gates exist): dev videos, caches A/B + manifests, LK stride8 → `results/d25_dev_lk8.csv`, D10 stride12 at each of the 5 configs → `results/d25_dev_d10_t{03,04,05,06,07}.csv`, A == B, meta check; refuses if any gate file G-0056..58 exists.
- `scripts/d25_gate.sh`: as d24_pp22.sh with guards on committed `Gate-committed · G-0056/57` (and G-0058 unless `Gate-withdrawn · G-0058` is in the Ledger), `PIN_LIGHT` env = the `--light-score` literal in each gate file, `--det-score 0.6`; arms LK `stride8 stride12` → `results/d25_gate_lk.csv` (40 × 20), D10 stride12 at PIN_LIGHT → `results/d25_gate_d10.csv` (480), D10 at 0.5 → `results/d25_gate_d10_05.csv` (480, skipped if PIN_LIGHT = 0.5); then `sdb.rescore` of every CSV against `data/personpath22_d25_kfv` → `results/*_vis.csv`, for A and B; A == B on all.
- [ ] Failing tests (pin tie rule; each gate mode's sentinel cases from Review Focus; script static/dry-run tests as test_d24_scripts.py); implement; full suite; commit.

### Task 4 (Orchestrator): dev preparation and pin
- [ ] `prepare --start 40 --n 20 --stop 60` with visible; manifests and GT checksums committed; smoke of d25_dev.sh on positions 60–61; `scripts/d25_dev.sh` in the background; A == B; commit raw dev results.
- [ ] `gate_stats pin-d25`; Ruling with the 5 exploratory means and the pin.

### Task 5 (Orchestrator): gate data and gates
- [ ] `prepare --start 63 --n 40` with visible; manifests and checksums committed. Gate files G-0056..G-0058 (or G-0058 withdrawn if pin 0.5) with `--light-score <pin>` and `--det-score 0.6`; record; Gate-committed entries.
- [ ] Before the gate run (final review, Important 2): `D25_SMOKE=1 PIN_LIGHT=<pin> scripts/d25_gate.sh` on positions 60–61 prepared with `--visible-zip` (frames, kf and kfv under runs/scratch); exit 0, rows, A == B on amodal and visible CSVs. Every `prepare` call passes explicit `--manifest` and `--skips`; the visible zip is checked to hold every eligible uid of positions 40–59 and 63–113 before preparation.

### Task 6 (Orchestrator): gate run and evaluation
- [ ] `PIN_LIGHT=<pin> scripts/d25_gate.sh` in the background; done = exit 0, row counts, A == B; commit raw results.
- [ ] Evaluate once (blind recompute), critique, outcome note, claim audit, closures; then the project review Ruling (budget 1 of 1).
