# D26 MOTSynth Replication Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution mode:** subagent-driven-development for Tasks 1–2 (code); Tasks 3–4 by the Orchestrator (data, alignment check, gate commits, long GPU/CPU run under research-orchestrator:long-job, evaluation).

**Step 4 answers (research-cycle):** evaluates gates G-0059..G-0061 (committed after the video manifest, before any cache or run on the 40 videos); runs long jobs; 4 tasks; changes results text. Not lite mode. No dev iteration.

**Goal:** Run Goal 18's fixed configuration (RT-DETR R50 at 0.6, D10 unchanged, LK every/4/8/12/16, D10 stride 12) on 40 MOTSynth videos (first 900 frames) and evaluate gates G-0059..G-0061 (copies of G-0053..G-0055).

**Architecture:** A new `sdb/motsynth.py` lists the three remote video archives, fetches only the sampled members over HTTP ranges, decodes 900 frames and writes MOT-format GT; every frame is scored through run_schedules' existing `--eval-frames/--eval-gt` path with an all-frames list (OC-196), so the run meta binds the GT checksums with no run_schedules change. Gate modes G-0059..G-0061 copy G-0053..G-0055 with D26 constants read from committed manifests; `scripts/d26_motsynth.sh` copies `scripts/d24_pp22.sh`.

**Tech Stack:** Python 3.12, urllib, zipfile, OpenCV, numpy, vendored TrackEval (`sdb.evaluate`), bash.

**Spec:** research/designs/2026-12-18-d26-motsynth-replication.md (OC-190..OC-196). Goal: research/goal-20-motsynth-replication.md.

## Global Constraints
- Source: `https://motchallenge.net/data/MOTSynth_{1,2,3}.zip` (members `MOTSynth_k/<NNN>.mp4`), annotations `data/raw/motsynth/MOTSynth_mot_annotations.zip` (`mot_annotations/<NNN>/gt/gt.txt`, seqinfo.ini). HTTP requests send `User-Agent: curl/8` and nothing identifying the user.
- Sequence name `ms<NNN>` (e.g. `ms051`); eligible = the 764 NNN in both the annotation zip and an archive; sample order `random.Random(20261218).sample(sorted(NNN), len)`; keep the first 40 that pass from `--start`; ≤ 10 skips (11th → exit 1, nothing left behind).
- Frames: first 900 decoded with `cv2.VideoCapture`, written `data/motsynth/ms<NNN>/img1/%08d.jpg` (JPEG quality 95), decoded twice, per-frame sha256 compared. Skip (logged) if < 900 frames decode, or GT has no row on frame 1, or GT's last frame < 900.
- GT rows for frames 1..900: `frame, id+1, x, y, w, h, conf, class, vis` with (flag 1, class 1) → conf 1 class 1, (flag 0, class 8) → conf 0 class 8; visibility kept; unclipped; any other (flag, class) or repeated id in a frame → exit 1 (whole run, as an unknown label in D24). seqinfo.ini: name, frameRate 20, seqLength 900, imWidth 1920, imHeight 1080, imExt .jpg.
- Scoring: `data/motsynth/keyframes.json` = {seq: [1..900]} for every prepared seq; runs pass `--eval-frames data/motsynth/keyframes.json --eval-gt data/motsynth` (OC-196).
- Manifests: `data_manifest/d26_motsynth_videos.txt` (sample order), `d26_motsynth_skips.txt`, `d26_motsynth_mp4.sha256` (`<sha>  data/raw/motsynth/videos/<NNN>.mp4`), `d26_motsynth_gt.sha256` (40 `data/motsynth/ms<NNN>/gt/gt.txt` lines + 1 `data/motsynth/keyframes.json` line, nothing else), `d26_motsynth_frames.sha256`, caches `runs/dets_rtdetr/motsynth`, `runs/dets_light/motsynth` (B `…_check`), `d26_motsynth_{rtdetr,light}.sha256`.
- Gates: seed 20261218, 40 seqs in name order, `numpy.random.default_rng(20261218).integers(0, 40, (10000, 40))`, 2.5 percentile; G-0059 HOTA CI lower D10 s12 − LK s8 > −1 (sentinel −1e9); G-0060 mean IDSW difference ≤ 0 (sentinel +1e9); G-0061 HOTA CI lower LK s8 − LK s12 > 0 (sentinel −1e9).
- Implementers run nothing on sample positions 0–59 except the unit tests' synthetic data; smoke only on positions 60–61 under runs/scratch. ≤ 4 workers, `taskset -c 0-6,8-11`. No co-author trailer. D24/D25 code, data and gates untouched.

## Review Focus
- A zip member that is STORED (not deflated) or the last member of an archive: range reads must still yield the exact bytes (zipfile CRC).
- A transient HTTP error mid-member: the partial mp4 must not be left as if complete (write `.partial`, rename after CRC + sha256).
- A video whose GT ends before frame 900 or starts after 1 (the grounding saw ends at 1706/1739/1773 and a start at 3): skipped, not truncated silently.
- Gate mode given a CSV scored without `--eval-gt` (meta eval_gt_sha256 null) or against another GT tree: sentinel.
- Script run with a GT manifest that passes `sha256sum -c` but has an extra or missing line: exit 4 before any cache.

---

### Task 1: `sdb/motsynth.py` (archive listing, range fetch, preparation, alignment check)

**Files:** create `sdb/motsynth.py`, `tests/test_motsynth.py`.

**Interfaces:**
- Produces:
  - `class RangeFile(io.RawIOBase)`: `RangeFile(url: str, opener=urllib.request.urlopen)`; seekable, size from HEAD Content-Length; reads via `Range: bytes=a-b`; a short read or non-206 response raises `OSError`.
  - `list_members(archives: dict[str, str], opener=...) -> dict[str, dict]` → `{NNN: {"archive": name, "member": "MOTSynth_k/NNN.mp4", "size": int, "crc": int}}`; CLI `python -m sdb.motsynth list --out data/raw/motsynth/members.json` (also records each archive's Content-Length and Last-Modified).
  - `eligible(members: dict, anno_zip: Path) -> list[str]`; `sample_order(ids, seed=20261218) -> list[str]`.
  - `fetch(nnn: str, members: dict, dest_dir: Path, opener=...) -> tuple[Path, str]` (path, sha256); writes `<NNN>.mp4.partial`, renames after zipfile's CRC check; an existing complete file with the recorded sha is reused.
  - `convert_gt(text: str, n_frames: int = 900) -> list[tuple]` (raises `ValueError` on unknown (flag, class) or repeated id); `gt_ok_span(rows) -> bool` (first frame 1 and last ≥ 900 before truncation).
  - `prepare_one(nnn, mp4: Path, anno_zip: Path, out: Path) -> str | None` (None = written; else skip reason).
  - CLI `python -m sdb.motsynth prepare --start S --n N --members JSON --anno-zip ZIP --videos-dir DIR --out DIR --manifest TXT --skips TXT [--mp4-manifest SHA]` (all paths explicit, no defaults; writes keyframes.json for the prepared seqs).
  - `align_iou(dets_npz: Path, gt_txt: Path, score: float = 0.6, offsets=range(-2, 3)) -> dict[int, float]` (mean over class-1 GT boxes of the best IoU with cached detections of frame t + offset scoring ≥ score; read the cache with the same loader run_schedules uses and its box format); CLI `python -m sdb.motsynth align --dets NPZ --gt GT` prints one `offset=<o> mean_iou=<v>` line per offset and `best=<o>`.

- [ ] Failing tests (synthetic zips built in tmp_path; HTTP faked with an `opener` that serves byte ranges from a local file): `test_rangefile_reads_member_exactly` (deflated and stored members, last member), `test_rangefile_short_read_raises`, `test_list_members_maps_ids`, `test_sample_order_seed` (`sample_order(["000","001","002"])` equals `random.Random(20261218).sample([...], 3)`), `test_fetch_partial_not_left_on_error`, `test_convert_gt_classes_and_ids` (row `1,0,10,20,30,40,1,1,0.5,…` → `(1, 1, 10, 20, 30, 40, 1, 1, 0.5)`; `…,0,8,…` → conf 0 class 8; rows with frame > 900 dropped), `test_convert_gt_unknown_class_raises`, `test_convert_gt_repeated_id_raises`, `test_prepare_skips_short_gt` (GT ending at 899 → skip reason, no dir left), `test_prepare_writes_layout` (a synthetic 905-frame mp4 written with cv2.VideoWriter: img1 has 900 jpgs, seqinfo seqLength 900, keyframes.json lists 1..900), `test_prepare_skip_limit` (11 skips → exit 1, nothing left), `test_align_iou_prefers_true_offset` (synthetic npz with boxes equal to GT at offset 0 → best=0).
- [ ] Implement; `.venv/bin/python -m pytest -q` green; smoke: `list` against the real server (writes data/raw/motsynth/members.json; 764 ids), then `prepare --start 60 --n 2` to runs/scratch/ms_smoke (+ `_videos.txt`, `_skips.txt`, `--videos-dir data/raw/motsynth/videos`); report the two names, sizes and decode counts; commit.

### Task 2: gate modes G-0059..G-0061 and `scripts/d26_motsynth.sh`

**Files:** modify `sdb/gate_stats.py`, `tests/test_gate_stats.py`; create `scripts/d26_motsynth.sh`, `tests/test_d26_scripts.py`.

**Interfaces:**
- Consumes: run_schedules CSV/meta (`eval_frames_sha256`, `eval_gt_sha256`, `dets_sha256`, `light_dets_sha256`, `carrier_config_sha256`, `tracker`, `det_score`, `git_commit`); the D24 gate helpers (`_ci_lower`, `_d10_diffs`, `_hota_by_phase`, IDSW mean as G-0054).
- Produces: `d26_gate(mode, paths, det_score, videos=None, gt_manifest=None, manifest=None, light_manifest=None) -> float`; CLI `G-0059 CAND BASE --det-score 0.6`, `G-0060 CAND BASE --det-score 0.6`, `G-0061 LKFILE --det-score 0.6`. Read at evaluation: seqs = `data_manifest/d26_motsynth_videos.txt` (exactly 40 `ms\d{3}`, sorted), `d26_motsynth_gt.sha256` (strict: 40 gt lines + 1 keyframes line), `d26_motsynth_{rtdetr,light}.sha256` (`<sha>  runs/dets_{rtdetr,light}/motsynth/ms<NNN>.npz`, exactly the 40). Sentinel unless every meta has det_score 0.6, dets_sha256 = RT-DETR lines, eval_frames_sha256 = the keyframes line, eval_gt_sha256 = the gt lines, the arm's tracker; D10 meta carrier_config_sha256 = sha256(configs/d10_attempt01.json), light_dets_sha256 = light lines; one non-empty git_commit; phase counts and seq sets as G-0053..G-0055.
- `scripts/d26_motsynth.sh`: as `scripts/d24_pp22.sh` with: guards on HEAD Ledger headings `Gate-committed · G-0059/60/61`, PIN=0.6, gate files tracked/unchanged with only `--det-score 0.6`; videos list tracked/unchanged; sdb/configs/scripts clean; `sha256sum -c data_manifest/d26_motsynth_gt.sha256` then the structure check via `sdb.gate_stats` parser (exit 4) before any cache; caches A/B to the D26 cache dirs, compare_dets, manifests; arms `lk every stride4 stride8 stride12 stride16` → `results/d26_motsynth_lk.csv` (40 × 41 = 1640 rows), D10 stride12 → `results/d26_motsynth_d10.csv` (480 rows), both with `--det-score 0.6 --eval-frames data/motsynth/keyframes.json --eval-gt data/motsynth`; A == B; meta check (exit 6); `D26_RESUME=1`; `D26_SMOKE=1` on `runs/scratch/ms_smoke_videos.txt` (frames runs/scratch/ms_smoke) with all outputs under runs/scratch/d26_smoke, refused if a smoke seq is in the 40.

- [ ] Failing tests: per mode the D24 sentinel cases plus `meta eval_gt_sha256 null → sentinel`, `eval_gt_sha256 of another tree → sentinel`, `GT manifest with an extra line → sentinel`, and one value test on synthetic CSVs against a hand computation with seed 20261218; script static/dry tests as tests/test_d24_scripts.py and tests/test_d25_scripts.py (guards, exit codes 4/5/7, structure check before any cache, smoke paths).
- [ ] Implement; full suite green; commit.

### Task 3 (Orchestrator): data, alignment check, gates, smoke
- [ ] Alignment (OC-193): RT-DETR cache on the two smoke videos (runs/scratch), `sdb.motsynth align` on each; offset 0 must be best, else stop for the owner. Record the numbers (process-log and data_manifest/README.md).
- [ ] `prepare --start 0 --n 40` → data/motsynth, manifests; write `d26_motsynth_gt.sha256` (strict format), `d26_motsynth_frames.sha256` (research/diagnostics/pp22_frames_sha256.py), `d26_motsynth_mp4.sha256`; README section; commit.
- [ ] Gate files G-0059..G-0061 (literal `--det-score 0.6`, the 40 names, the GT manifest lines named); commit; `gate_check record`; Gate-committed entries; commit.
- [ ] `D26_SMOKE=1 PIN=0.6 scripts/d26_motsynth.sh` on the smoke pair: exit 0, rows, A == B, peak memory.

### Task 4 (Orchestrator): gate run and evaluation
- [ ] `PIN=0.6 scripts/d26_motsynth.sh` in the background (long-job); done = exit 0, 1640 / 480 rows, A == B; tracked A/B record (as research/diagnostics/d25_ab_record.txt); commit raw results.
- [ ] Evaluate once with a blind recompute, results-critique, outcome note with a reported-numbers script, claim audit, closures, merge; then the project review Ruling (budget 1 of 1).
