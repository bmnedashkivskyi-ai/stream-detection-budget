# D27 Caltech Replication Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution mode:** subagent-driven-development for Tasks 1–2 (code); Tasks 3–4 by the Orchestrator (data, alignment check, gate commits, long GPU/CPU run under research-orchestrator:long-job, evaluation).

**Step 4 answers (research-cycle):** evaluates gates G-0062..G-0064 (committed after the video manifest, before any cache or run on the 40 videos); runs long jobs; 4 tasks; changes results text. Not lite mode. No dev iteration.

**Goal:** Run Goal 20's fixed configuration (RT-DETR R50 at 0.6, D10 unchanged, LK every/4/8/12/16, D10 stride 12) on 40 Caltech Pedestrians videos (first 900 frames) and evaluate gates G-0062..G-0064 (copies of G-0059..G-0061).

**Architecture:** A new `sdb/caltech.py` reads the one remote zip over HTTP GET ranges (the download URL redirects to an object store that refuses HEAD), applies the density rule to the already-extracted .vbb files, fetches only the sampled .seq members, copies their first 900 JPEG frames byte for byte and writes MOT-format GT. Every frame is scored through run_schedules' `--eval-frames/--eval-gt` path with an all-frames list (as OC-196). Gate modes G-0062..G-0064 copy G-0059..G-0061 with D27 constants; `scripts/d27_caltech.sh` copies `scripts/d26_motsynth.sh`.

**Tech Stack:** Python 3.12, urllib, zipfile, scipy.io (loadmat), OpenCV, numpy, vendored TrackEval (`sdb.evaluate`), bash.

**Spec:** research/designs/2026-12-23-d27-caltech-replication.md (OC-197..OC-202). Goal: research/goal-21-caltech-replication.md.

## Global Constraints
- Source: `https://data.caltech.edu/api/records/f6rph-90m20/files/data_and_labels.zip/content` (11,848,898,217 B; members `{Train,Test}/setNN/setNN/VNNN.seq`); annotations already extracted to `data/raw/caltech/annotations/setNN/VNNN.vbb` (checksums `data_manifest/d27_caltech_annotations.sha256`). HTTP requests send `User-Agent: curl/8` and nothing identifying the user; only GET with `Range`, never HEAD.
- Sequence name `cNN_VNNN` (set06/V011 → `c06_V011`).
- Eligible (OC-197): .vbb nFrame ≥ 900, and frames 1..900 hold ≥ 900 `person` boxes from ≥ 2 distinct `person` ids (62 names today). Sample order `random.Random(20261223).sample(sorted(eligible), len(eligible))`; keep the first 40 that pass from `--start`; ≤ 10 skips (11th → exit 1, nothing left behind); positions 60–61 are the alignment/smoke pair.
- .seq (OC-198): Norpix header 1,024 B (uint32 0xFEED at 0; at 548 nine uint32 width, height, bitDepth, bitDepthReal, sizeBytes, imageFormat, numFrames, pad, trueImageSize; float64 fps at 584); imageFormat must be 201 (JPEG); frame k: uint32 n, then n − 4 bytes of JPEG starting FFD8 and ending FFD9, then 16 bytes. Parsed frame count must equal header numFrames and the .vbb nFrame. Frames 1..900 = the first 900 JPEGs, written byte for byte to `data/caltech/<name>/img1/%08d.jpg`, each decoded once with OpenCV to check 480×640×3. Any violation → skip (logged), not crash.
- GT (OC-199), frames 1..900, vbb frame index i → frame i + 1: row `frame, id, x, y, w, h, conf, class, vis` with x, y, w, h = `pos`; `person` → conf 1 class 1; `people`, `person?`, `person-fa` → conf 0 class 8; id = vbb id; vis = area(posv ∩ pos)/area(pos) if occl = 1 and posv has w, h > 0, else 1; unclipped; any other label → exit 1 (whole run). seqinfo.ini: name, frameRate 30, seqLength 900, imWidth 640, imHeight 480, imExt .jpg.
- Scoring: `data/caltech/keyframes.json` = {seq: [1..900]} for every prepared seq; runs pass `--eval-frames data/caltech/keyframes.json --eval-gt data/caltech`.
- Manifests: `data_manifest/d27_caltech_videos.txt` (sample order), `d27_caltech_skips.txt`, `d27_caltech_shifts.txt` (`<name> <shift>`, amendment), `d27_caltech_seq.sha256` (`<sha>  data/raw/caltech/videos/<name>.seq`), `d27_caltech_gt.sha256` (40 `data/caltech/<name>/gt/gt.txt` lines + 1 `data/caltech/keyframes.json` line, nothing else), `d27_caltech_frames.sha256`, caches `runs/dets_rtdetr/caltech`, `runs/dets_light/caltech` (B `…_check`), `d27_caltech_{rtdetr,light}.sha256`.
- Gates: seed 20261223, 40 seqs in name order, `numpy.random.default_rng(20261223).integers(0, 40, (10000, 40))`, 2.5 percentile; G-0062 HOTA CI lower D10 s12 − LK s8 > −1 (sentinel −1e9); G-0063 mean IDSW difference ≤ 0 (sentinel +1e9); G-0064 HOTA CI lower LK s8 − LK s12 > 0 (sentinel −1e9).
- Implementers run nothing on sample positions 0–59 except the unit tests' synthetic data; smoke only on positions 60–61 under runs/scratch. ≤ 4 workers, `taskset -c 0-6,8-11`. No co-author trailer. D24–D26 code, data and gates untouched (importing an unchanged D26 function is allowed).

## Review Focus
- The server answers a range request with 200 and the whole 11.8 GB body (or a redirect target that expired): the reader must raise on any status other than 206 and on a short read, not stream the body.
- A .seq whose frame lacks FFD8/FFD9, whose trailer is not 16 bytes, or whose frame count differs from the header or the .vbb: a logged skip with no directory left, not an exception that stops the run.
- `scipy.io.loadmat(squeeze_me=True)` collapses a frame with one box to a bare struct and an empty frame to an empty array: one, many and zero boxes per frame must all convert.
- A .vbb label outside the four known ones: exit 1 before anything is written.
- Gate mode given a CSV scored without `--eval-gt` (meta eval_gt_sha256 null) or against another GT tree, or a GT manifest with an extra line: sentinel.

---

### Task 1: `sdb/caltech.py` (range reader, eligibility, .seq parser, GT, preparation)

**Files:** create `sdb/caltech.py`, `tests/test_caltech.py`.

**Interfaces:**
- Produces:
  - `class GetRangeFile(io.RawIOBase)`: `GetRangeFile(url: str, size: int | None = None, opener=urllib.request.urlopen)`; seekable; if size is None it is read from `Content-Range` of a GET `bytes=0-0`; every read is a GET with `Range: bytes=a-b`; non-206 or short read raises `OSError`.
  - `list_members(url, opener=...) -> dict[str, dict]` → `{name: {"member": str, "size": int, "crc": int}}`; CLI `python -m sdb.caltech list --out data/raw/caltech/members.json` (137 names).
  - `read_vbb(path: Path) -> tuple[int, list[list[dict]], list[str]]` (nFrame; per frame a list of `{"id", "pos", "posv", "occl"}`; labels by id − 1).
  - `eligible(anno_dir: Path) -> list[str]`; `sample_order(names, seed=20261223) -> list[str]`; CLI `python -m sdb.caltech eligible --anno-dir DIR` prints the count and the names.
  - `parse_seq(data: bytes) -> tuple[dict, list[bytes]]` (header dict, JPEG frames); raises `SeqError` on any format violation.
  - `vbb_to_mot(path: Path, n_frames: int = 900) -> list[tuple]` (raises `ValueError` on an unknown label).
  - `fetch(name, members, dest_dir, url=URL, opener=...) -> tuple[Path, str]` (`.partial`, renamed after zipfile CRC; an existing complete file with the recorded sha is reused).
  - `prepare_one(name, seq_path: Path, anno_dir: Path, out: Path) -> str | None` (None = written; else skip reason).
  - CLI `python -m sdb.caltech prepare --start S --n N --members JSON --anno-dir DIR --videos-dir DIR --out DIR --manifest TXT --skips TXT [--seq-manifest SHA]` (all paths explicit; writes keyframes.json for the prepared seqs).
  - CLI `python -m sdb.caltech align --dets NPZ --gt GT` = `sdb.motsynth.align_iou` (imported, unchanged), same output lines.

- [ ] Failing tests (synthetic .vbb written with `scipy.io.savemat` in the vbb struct layout; synthetic .seq bytes built from cv2.imencode JPEGs; a synthetic zip served by a fake `opener` that honours Range and can be told to answer 200): `test_getrange_reads_member_exactly` (deflated and stored, last member), `test_getrange_non206_raises`, `test_getrange_short_read_raises`, `test_list_members_names` (`Test/set06/set06/V011.seq` → `c06_V011`), `test_read_vbb_zero_one_many_boxes`, `test_eligible_rule` (899 person boxes → out; 900 from one id → out; 900 from two ids → in; `people` boxes not counted; nFrame 899 → out), `test_sample_order_seed` (equals `random.Random(20261223).sample(sorted(x), len(x))`), `test_parse_seq_roundtrip` (3 frames → the same 3 JPEG byte strings, header fields), `test_parse_seq_bad_marker_raises`, `test_parse_seq_count_mismatch_raises`, `test_vbb_to_mot_rows` (person at vbb frame 0 pos [10,20,30,40] id 3 → `(1, 3, 10, 20, 30, 40, 1, 1, 1.0)`; `people` → conf 0 class 8; occluded with posv [10,20,30,20] → vis 0.5; frame index 900 dropped), `test_vbb_to_mot_unknown_label_raises`, `test_prepare_writes_layout` (905-frame synthetic seq: 900 jpgs byte-identical to the seq frames, seqinfo values, keyframes.json 1..900), `test_prepare_skips_bad_seq` (skip reason, no dir left), `test_prepare_skip_limit` (11 skips → exit 1, nothing left).
- [ ] Implement; `.venv/bin/python -m pytest -q` green; smoke: `list` against the real server (writes data/raw/caltech/members.json; 137 names), `eligible` (62), then `prepare --start 60 --n 2` to runs/scratch/cal_smoke (+ `_videos.txt`, `_skips.txt`, `--videos-dir data/raw/caltech/videos`); report the two names, frame counts and box counts; commit.

### Task 2: gate modes G-0062..G-0064 and `scripts/d27_caltech.sh`

**Files:** modify `sdb/gate_stats.py`, `tests/test_gate_stats.py`; create `scripts/d27_caltech.sh`, `tests/test_d27_scripts.py`.

**Interfaces:**
- Consumes: run_schedules CSV/meta fields as the D26 block; the D26 helpers' logic (copied as `_d27_*`, per OC-202).
- Produces: `d27_gate(mode, paths, det_score, videos=None, gt_manifest=None, manifest=None, light_manifest=None) -> float`; CLI `G-0062 CAND BASE --det-score 0.6`, `G-0063 CAND BASE --det-score 0.6`, `G-0064 LKFILE --det-score 0.6`. Read at evaluation: `data_manifest/d27_caltech_videos.txt` (exactly 40 names matching `c\d{2}_V\d{3}`, sorted), `d27_caltech_gt.sha256` (strict: 40 gt lines + 1 keyframes line), `d27_caltech_{rtdetr,light}.sha256` (`<sha>  runs/dets_{rtdetr,light}/caltech/<name>.npz`, exactly the 40). Sentinel conditions as the D26 block.
- `scripts/d27_caltech.sh`: as `scripts/d26_motsynth.sh` with Ledger headings `Gate-committed · G-0062/63/64`, the D27 manifests, cache dirs and results `results/d27_caltech_lk.csv` (1640 rows), `results/d27_caltech_d10.csv` (480 rows), `--eval-frames data/caltech/keyframes.json --eval-gt data/caltech`; `D27_RESUME=1`; `D27_SMOKE=1` on `runs/scratch/cal_smoke_videos.txt` (frames runs/scratch/cal_smoke) with all outputs under runs/scratch/d27_smoke, refused if a smoke seq is in the 40.

- [ ] Failing tests: per mode the D26 sentinel cases (eval_gt_sha256 null; another tree; GT manifest with an extra line; wrong det_score; wrong carrier config) and one value test on synthetic CSVs against a hand computation with seed 20261223; script static/dry tests as tests/test_d26_scripts.py.
- [ ] Implement; full suite green; commit.

### Task 3 (Orchestrator): data, alignment check, gates, smoke
- [x] Alignment (OC-200): failed on the smoke pair; owner Rulings 2026-12-23 ("check more videos", "frame shift decided per recording set") → sets 00, 01, 02, 06, 08 shifted (img1 frame k = .seq frame k + 1, GT unchanged); post-check 9 of 10 at offset 0. Numbers in process-log; README section.
- [ ] **Amendment (owner Rulings 2026-12-23, final review):** code binds the shift — `SHIFT_SETS`, `sdb.caltech verify`, script pre-cache checks of `data_manifest/d27_caltech_shifts.txt` and `d27_caltech_frames.sha256`.
- [ ] Smoke pair re-prepared with the shift: delete runs/scratch/cal_smoke*, then `prepare --start 60 --n 2 --shift-sets 00,01,02,06,08 --shifts runs/scratch/cal_smoke_shifts.txt --manifest runs/scratch/cal_smoke_videos.txt --skips runs/scratch/cal_smoke_skips.txt --members data/raw/caltech/members.json --anno-dir data/raw/caltech/annotations --videos-dir data/raw/caltech/videos --out runs/scratch/cal_smoke`.
- [ ] `prepare --start 0 --n 40 --shift-sets 00,01,02,06,08 --shifts data_manifest/d27_caltech_shifts.txt --seq-manifest data_manifest/d27_caltech_seq.sha256 --manifest data_manifest/d27_caltech_videos.txt --skips data_manifest/d27_caltech_skips.txt --members data/raw/caltech/members.json --anno-dir data/raw/caltech/annotations --videos-dir data/raw/caltech/videos --out data/caltech` → manifests (all of videos, skips, shifts, seq present before commit); `d27_caltech_gt.sha256` (strict format), `d27_caltech_frames.sha256` (research/diagnostics/pp22_frames_sha256.py); `sdb.caltech verify` passes; README section (licence CC BY 4.0, the shift and its Rulings); commit. The outcome note states that OC-199/OC-200's frame mapping was replaced for five sets.
- [ ] Gate files G-0062..G-0064 generated from G-0059..G-0061 by research/diagnostics/d27_make_gates.py; commit; `gate_check record`; Gate-committed entries; commit.
- [ ] `D27_SMOKE=1 PIN=0.6 scripts/d27_caltech.sh` on the smoke pair: exit 0, rows, A == B, peak memory.

### Task 4 (Orchestrator): gate run and evaluation
- [ ] `PIN=0.6 scripts/d27_caltech.sh` in the background (long-job); done = exit 0, 1640 / 480 rows, A == B; tracked A/B record; commit raw results.
- [ ] Evaluate once with a blind recompute, results-critique, outcome note with a reported-numbers script, claim audit, closures, merge; then the project review Ruling (budget 1 of 1).
