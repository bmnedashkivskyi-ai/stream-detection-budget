# D28 script review (2026-12-27)

Scope: scripts/d28_substitute.sh, configs/d28_light_rtdetr.json against the Design Note "Arms" and OC-203..OC-207; sdb/run_schedules.py and sdb/track.py read-only. The script was not run.

## Critical
No findings.

## Important
No findings.

## Minor
1. scripts/d28_substitute.sh:50-57 (meta check) does not compare the rest of the original argv. `--schedules`, `--seqs`, `--eval-gt` and `--data` are carried by `argv_for` (:20-33), but the check never confirms it. `dets_sha256` and `eval_gt_sha256` key sets cover the seqs. `--schedules stride12` and `--data` are not checked. A cheap addition: assert that the new meta argv equals the original argv with exactly the 4 replaced values (`--light-dets`, `--carrier-config`, `--runs`, `--out`; `--resume` removed; `--workers` is 4 in all three originals) and that `m["argv"][1:]` has no `--resume`. Nothing is wrong today. The check is weaker than the stated requirement ("inputs equal the originals").
2. scripts/d28_substitute.sh:50-57 does not check `git_dirty`. `results/` is not git-ignored, so metas of later sets will probably have `git_dirty: true`. This is harmless (`git_commit` and the clean check at :13 cover sdb/configs/scripts), but note it when reading the metas.
3. The B run's `.timing.json` and meta land in runs/d28/check (:39); A's land in results/. Both are outside the `diff -r` of the runs dirs, as intended (timings are not byte-stable). No action. Do not compare timings A vs B.

## Verified (no issue)
- argv handling, :20-33: `argv[0]` is the script path, and `[1:]` drops it. `--resume` is dropped. It was only in the motsynth original (d26); the pp22 (d24) and caltech (d27) originals have none. The `rep` keys `--light-dets`, `--carrier-config`, `--runs`, `--out` and `--workers` are replaced in place, and the assert guarantees each is present. `--light-dets` = that run's own `--dets` (runs/dets_rtdetr/<set>). All paths are relative and the script does `cd` to the repo root (:8). Because a fresh state is built (no `--resume`), `rm -rf runs, .state, .log` at :39 is consistent. `state_dir` = `runs + ".state"` (run_schedules.py:286-288), so the cleanup is complete, and the state is outside the A/B run-dir diff.
- Workers and taskset: `--workers 4` and `taskset -c 0-6,8-11` (:10), as in OC-207.
- Config: `diff` against configs/d10_attempt01.json shows only `light_model` (mobilenet_v3_large_fpn → rtdetr_r50vd) and `light_score` (0.5 → 0.6), as in OC-203.
- Model check, run_schedules.py:588-600: requires the `model` field of every light cache to equal `light_model`. I checked all 120 npz files under runs/dets_rtdetr/{pp22,motsynth,caltech}: all are `rtdetr_r50vd`. The check passes, and a wrong cache would fail loudly.
- `light_score` semantics, track.py:834: `light_dets["scores"] >= light_score`, applied to whatever cache is passed. It applies to the RT-DETR cache scores exactly as 0.5 applied to the light cache's scores. `det_score` (call frames) is `>= 0.6` on the same cache (track.py:~846). With the identical cache, light score 0.6 and det score 0.6, the light boxes on non-call frames equal what the detector would return there. This is the intended "substitute" arm. Consequence for interpretation: D10rt is an upper-bound light detector, and its cost is not an ordinary light-model cost. Neither the CSV nor `calls` carries it. The CSV FIELDS (run_schedules.py:56) have no ms_per_frame. Light timing is only the `light_frames` counter in the timing file. No other place in sdb/ depends on the light model name beyond the cache/config equality check (rg: mobilenet/rtdetr appear only in detect.py).
- Meta check (:44-57): `light_dets_sha256 == o["dets_sha256"]` (RT-DETR cache is the light input), `dets_sha256`, `det_score`, `eval_frames_sha256`, `eval_gt_sha256`, `carrier_config_sha256` = sha of the new config, `tracker == "light"`, and `git_commit == HEAD0`; both A and B are checked. The heredoc and `|| {` continuation parse correctly. Exit codes: 6 meta, 3 A≠B (ab_check.sh: `cmp` CSV plus `diff -r -x '*.log'` on runs dirs), 2 unclean tree. The line-count check against the original CSV is at :41-42.
- Unclean-tree guard (:13) covers sdb, configs and scripts. It would refuse to start if they were edited after commit f6baf0e. The latest commit of both files is f6baf0e, and the working tree was clean at the review start.
- No sdb change is needed (OC-206 holds).
