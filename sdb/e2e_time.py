"""D21 (OC-158..OC-162): live end-to-end time per frame of D10 at stride 12 and LK at stride 8.

Per (sequence, arm, repeat), phase 0, in one process:
  detector stage: per detector frame t in order (heavy on call frames (t - 1) % k == 0; for D10 the
  light detector on non-call frames t >= 2): read the JPEG, decode_jpeg on the device, sync (decode
  time ends), model([transform(img)])[0], person filter, .cpu(), sync (forward time ends);
  tracker stage: the whole sdb.track.run_sequence on the cached dets (D10: cached light dets, config).
  e2e_ms_per_frame = (decode_ms + det_ms + track_ms) / frames.

Order (OC-159): sequences sorted; per sequence every frame file is read once (untimed); repeats
r = 1, 2, 3 of the gated arms, (d10_s12, lk_s8) for odd r and (lk_s8, d10_s12) for even r; then
lk_s4, lk_s12, lk_s1 with repeat 1. One untimed warm-up before the first sequence run: 20 frames
of each detector and one run_sequence (D10 carrier, stride 12) on the first 50 frames.

Checks (OC-161), any failure stops the run with exit 1 and no row for that sequence:
  (a) every repeat of d10_s12 and lk_s8: the MOT text equals byte for byte the reference
      (--ref-d10 / --ref-lk8 DIR/<seq>.txt; without them a fresh untimed run_sequence on the same
      input, written by write_mot);
  (b) first repeat of each gated arm: per detector frame the live person boxes match the cache
      (same count, max |dbox| <= BOX_TOL, max |dscore| <= SCORE_TOL of sdb.compare_dets);
  (c) every arm: calls of run_sequence and of the detector stage equal the schedule's, and light
      frames (detector stage and run_sequence's timing) equal the non-call frames t >= 2 (0 for LK).

Output: CSV (header FIELDS, floats via repr) rewritten atomically after each completed sequence;
--resume keeps the sequences complete in it and skips them (a partial sequence is redone from
repeat 1). <out>.meta.json: commit, dirty flag, GPU name, versions, cache and config sha256, argv,
start / end times, resumed.
--limit N (smoke runs only, refused with --ref-*): frames 1..N and both caches truncated to them.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.io import decode_jpeg, read_file

from sdb import detect
from sdb.compare_dets import BOX_TOL, SCORE_TOL
from sdb.track import parse_light_config, run_sequence, stride_schedule, write_mot

ARMS: dict[str, tuple[str, int]] = {"d10_s12": ("light", 12), "lk_s8": ("lk", 8), "lk_s4": ("lk", 4),
                                    "lk_s12": ("lk", 12), "lk_s1": ("lk", 1)}
GATED = ("d10_s12", "lk_s8")
REPORT = ("lk_s4", "lk_s12", "lk_s1")
N_REPEATS = 3
FIELDS = ["seq", "arm", "repeat", "frames", "calls", "light_frames", "decode_ms", "det_ms",
          "track_ms", "e2e_ms_per_frame"]
WARMUP_DET_FRAMES = 20
WARMUP_TRACK_FRAMES = 50
REPO = Path(__file__).resolve().parents[1]

_now = time.perf_counter   # the clock of every timed interval (tests replace it)


class CheckError(RuntimeError):
    """An OC-161 check failed: the run stops, no row for the sequence."""


def run_order() -> list[tuple[str, int]]:
    """(arm, repeat) in the order they run on one sequence (OC-159)."""
    out = []
    for r in range(1, N_REPEATS + 1):
        out += [(a, r) for a in (GATED if r % 2 else GATED[::-1])]
    return out + [(a, 1) for a in REPORT]


def detector_plan(n_frames: int, carrier: str, k: int) -> list[tuple[int, str]]:
    """(t, "heavy" | "light") in frame order: heavy on (t - 1) % k == 0, light (carrier "light" only)
    on the other frames t >= 2."""
    out = []
    for t in range(1, n_frames + 1):
        if (t - 1) % k == 0:
            out.append((t, "heavy"))
        elif carrier == "light" and t >= 2:
            out.append((t, "light"))
    return out


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


@torch.inference_mode()
def detector_stage(frame_files, plan, models: dict, device: str):
    """Run plan's detectors; returns ({t: (boxes (n,4) float32, scores (n,) float32)}, decode_ms, det_ms).
    decode_ms sums file read + decode, det_ms forward + person filter + copy to CPU."""
    live, dec, det = {}, 0.0, 0.0
    for t, kind in plan:
        model, transform = models[kind]
        t0 = _now()
        img = decode_jpeg(read_file(str(frame_files[t - 1])), device=device)
        _sync(device)
        t1 = _now()
        out = model([transform(img)])[0]
        keep = out["labels"] == detect.COCO_PERSON
        b = out["boxes"][keep].float().cpu()
        s = out["scores"][keep].float().cpu()
        _sync(device)
        t2 = _now()
        dec += (t1 - t0) * 1000.0
        det += (t2 - t1) * 1000.0
        live[t] = (b.numpy(), s.numpy())
    return live, dec, det


def truncate_cache(d: dict, n: int) -> dict:
    """A copy of a detection cache restricted to frames 1..n (boxes, scores, frame filtered;
    n_frames = n; ms_per_frame sliced); other keys kept."""
    m = np.asarray(d["frame"]) <= n
    out = dict(d)
    out["boxes"] = np.asarray(d["boxes"])[m]
    out["scores"] = np.asarray(d["scores"])[m]
    out["frame"] = np.asarray(d["frame"])[m]
    out["n_frames"] = np.int32(n)
    out["ms_per_frame"] = np.asarray(d["ms_per_frame"])[:n]
    return out


def check_live(live, cache: dict, frames) -> None:
    """OC-161 (b): per frame t in frames, live[t] has the cache's box count, max |dbox| <= BOX_TOL and
    max |dscore| <= SCORE_TOL (boxes in detector order, as sdb.compare_dets)."""
    for t in frames:
        if t not in live:
            raise CheckError(f"frame {t}: no live detections")
        b, s = live[t]
        m = np.asarray(cache["frame"]) == t
        cb, cs = np.asarray(cache["boxes"])[m], np.asarray(cache["scores"])[m]
        if len(b) != len(cb) or len(s) != len(cs):
            raise CheckError(f"frame {t}: box count {len(b)} live != {len(cb)} cached")
        if not len(cb):
            continue
        db = float(np.max(np.abs(np.asarray(b, np.float64) - cb)))
        ds = float(np.max(np.abs(np.asarray(s, np.float64) - cs)))
        if db > BOX_TOL:
            raise CheckError(f"frame {t}: max |dbox| {db!r} > {BOX_TOL}")
        if ds > SCORE_TOL:
            raise CheckError(f"frame {t}: max |dscore| {ds!r} > {SCORE_TOL}")


def _track(frame_files, carrier: str, k: int, dets, light_dets, carrier_cfg, timing):
    kw = (dict(carrier="light", light_dets=light_dets, carrier_cfg=carrier_cfg)
          if carrier == "light" else {})
    return run_sequence(frame_files, dets, stride_schedule(k, 0), timing=timing, **kw)


def _mot_bytes(rows) -> bytes:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "mot.txt"
        write_mot(rows, p)
        return p.read_bytes()


def time_arm(frame_files, arm, dets, light_dets, carrier_cfg, models, device,
             ref_path: Path | None, check_boxes: bool) -> dict:
    """One timed run of `arm` on one sequence; returns the CSV row fields except seq / repeat.
    ref_path: MOT file the output must equal (check a); check_boxes: check b. Check c always."""
    carrier, k = ARMS[arm]
    n = len(frame_files)
    plan = detector_plan(n, carrier, k)
    live, decode_ms, det_ms = detector_stage(frame_files, plan, models, device)
    timing: dict = {}
    t0 = _now()
    rows, n_calls = _track(frame_files, carrier, k, dets, light_dets, carrier_cfg, timing)
    track_ms = (_now() - t0) * 1000.0
    heavy = [t for t, kind in plan if kind == "heavy"]
    light = [t for t, kind in plan if kind == "light"]
    want_calls = 1 + (n - 1) // k
    want_light = n - want_calls if carrier == "light" else 0
    if n_calls != want_calls or len(heavy) != want_calls:
        raise CheckError(f"{arm}: calls run_sequence {n_calls}, detector stage {len(heavy)}, "
                         f"schedule {want_calls}")
    got_light = int(timing.get("light_frames", 0))
    if len(light) != want_light or got_light != want_light:
        raise CheckError(f"{arm}: light frames detector stage {len(light)}, run_sequence {got_light}, "
                         f"want {want_light}")
    if check_boxes:
        check_live(live, dets, heavy)
        if light:
            check_live(live, light_dets, light)
    if ref_path is not None and _mot_bytes(rows) != Path(ref_path).read_bytes():
        raise CheckError(f"{arm}: tracker output differs from the reference {ref_path}")
    return {"arm": arm, "frames": n, "calls": n_calls, "light_frames": len(light),
            "decode_ms": decode_ms, "det_ms": det_ms, "track_ms": track_ms,
            "e2e_ms_per_frame": (decode_ms + det_ms + track_ms) / n}


def warm_up(frame_files, dets, light_dets, carrier_cfg, models, device) -> None:
    """Untimed: 20 frames of each detector, one run_sequence (D10, stride 12) on the first 50 frames."""
    m = min(WARMUP_DET_FRAMES, len(frame_files))
    for kind in ("heavy", "light"):
        detector_stage(frame_files, [(t, kind) for t in range(1, m + 1)], models, device)
    n = min(WARMUP_TRACK_FRAMES, len(frame_files))
    _track(frame_files[:n], "light", 12, truncate_cache(dets, n), truncate_cache(light_dets, n),
           carrier_cfg, {})


def _sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git(*args) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True, cwd=REPO).stdout


def _write_atomic(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as fh:
        write(fh)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    def w(fh):
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    _write_atomic(path, w)


def meta_path(out: Path) -> Path:
    return out.with_name(out.name + ".meta.json")


def _row(seq: str, repeat: int, r: dict) -> dict:
    return {"seq": seq, "repeat": repeat,
            **{k: repr(v) if isinstance(v, float) else v for k, v in r.items()}}


def complete_rows(path: Path, seqs) -> list[dict]:
    """--resume: the rows of the sequences complete in `path` (all run_order() (arm, repeat) pairs,
    once each), in file order; rows of incomplete sequences are dropped. ValueError if the file is
    not an e2e_time CSV or names a sequence outside seqs."""
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        if rd.fieldnames != FIELDS:
            raise ValueError(f"{path}: header {rd.fieldnames} != {FIELDS}")
        rows = list(rd)
    by: dict = {}
    for r in rows:
        if r["seq"] not in seqs:
            raise ValueError(f"{path}: sequence {r['seq']!r} not in --seqs")
        by.setdefault(r["seq"], []).append((r["arm"], int(r["repeat"])))
    want = sorted(run_order())
    done = {q for q, got in by.items() if sorted(got) == want}
    return [r for r in rows if r["seq"] in done]


RESUME_SAME = ("seqs", "dets_sha256", "light_dets_sha256", "carrier_config_sha256", "limit")


def check_resume(out: Path, meta: dict, kept: list[dict], frames: dict) -> dict:
    """--resume: the previous <out>.meta.json must record the same sequence list, cache sha256s,
    carrier-config sha256 and --limit as this run, and every kept row's `frames` must equal the
    current frame count of its sequence; else ValueError (nothing has been changed). Returns the
    previous meta."""
    mp = meta_path(out)
    if not mp.is_file():
        raise ValueError(f"--resume: {mp} missing; cannot confirm the kept rows come from this input")
    try:
        prev = json.loads(mp.read_text())
    except ValueError as e:
        raise ValueError(f"--resume: {mp} unreadable: {e}")
    for k in RESUME_SAME:
        if prev.get(k) != meta[k]:
            raise ValueError(f"--resume: {k} differs from the previous run ({mp})")
    for r in kept:
        if int(r["frames"]) != frames[r["seq"]]:
            raise ValueError(f"--resume: kept row {r['seq']} {r['arm']} {r['repeat']} has frames "
                             f"{r['frames']}, sequence now has {frames[r['seq']]}")
    return prev


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="split dir holding sequence dirs")
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--dets", type=Path, required=True, help="dir of <seq>.npz expensive-detector caches")
    ap.add_argument("--light-dets", type=Path, required=True, help="dir of <seq>.npz light-detector caches")
    ap.add_argument("--carrier-config", type=Path, required=True, help="D10 light-carrier config JSON")
    ap.add_argument("--out", type=Path, required=True, help="CSV")
    ap.add_argument("--ref-d10", type=Path, help="dir of <seq>.txt reference MOT files of d10_s12")
    ap.add_argument("--ref-lk8", type=Path, help="dir of <seq>.txt reference MOT files of lk_s8")
    ap.add_argument("--limit", type=int, default=None, help="frames per sequence (smoke runs only)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    if len(set(a.seqs)) != len(a.seqs):
        ap.error("duplicate names in --seqs")
    if (a.ref_d10 is None) != (a.ref_lk8 is None):
        ap.error("--ref-d10 and --ref-lk8 go together")
    if a.limit is not None and a.ref_d10 is not None:
        ap.error("--limit is for smoke runs only; not with --ref-d10/--ref-lk8")
    if a.limit is not None and a.limit < 1:
        ap.error("--limit must be >= 1")
    raw_argv = list(sys.argv if argv is None else ["sdb.e2e_time", *argv])
    start = datetime.datetime.now(datetime.timezone.utc).isoformat()
    seqs = sorted(a.seqs)
    refs = {"d10_s12": a.ref_d10, "lk_s8": a.ref_lk8}

    # validation, before anything is written
    try:
        carrier_cfg, carrier_sha = parse_light_config(a.carrier_config)
        files: dict = {}
        for q in seqs:
            fs = sorted((a.data / q / "img1").glob("*.jpg"))
            if not fs:
                raise ValueError(f"no frames in {a.data / q / 'img1'}")
            for path, want_model in ((a.dets / f"{q}.npz", None),
                                     (a.light_dets / f"{q}.npz", carrier_cfg["light_model"])):
                with np.load(path) as z:
                    nf = int(z["n_frames"])
                    got = str(z["model"]) if "model" in z.files else None
                if nf != len(fs):
                    raise ValueError(f"{path}: n_frames {nf}, sequence has {len(fs)} frames")
                if got != want_model:
                    raise ValueError(f"{path}: model {got!r}, want {want_model!r}")
            for arm, d in refs.items():
                if d is not None and not (d / f"{q}.txt").is_file():
                    raise ValueError(f"reference missing: {d / f'{q}.txt'}")
            files[q] = fs[:a.limit] if a.limit else fs
        kept = complete_rows(a.out, seqs) if a.resume and a.out.exists() else []
        meta = {
            "git_commit": _git("rev-parse", "HEAD").strip(),
            "git_dirty": bool(_git("status", "--porcelain").strip()),
            "gpu_name": torch.cuda.get_device_name(a.device) if a.device.startswith("cuda") else None,
            "device": a.device,
            "deterministic": False,   # torch default settings, as the cache runs (OC-160 ruling)
            "versions": {"torch": torch.__version__, "torchvision": __import__("torchvision").__version__,
                         "opencv": __import__("cv2").__version__, "numpy": np.__version__},
            "seqs": seqs,
            "dets_sha256": {q: _sha_file(a.dets / f"{q}.npz") for q in seqs},
            "light_dets_sha256": {q: _sha_file(a.light_dets / f"{q}.npz") for q in seqs},
            "carrier_config_sha256": carrier_sha,
            "argv": raw_argv, "limit": a.limit, "start_time": start, "end_time": None,
            "resumed": bool(a.resume), "kept_sequences": sorted({r["seq"] for r in kept}),
        }
        if a.resume and a.out.exists():
            prev = check_resume(a.out, meta, kept, {q: len(f) for q, f in files.items()})
            meta["previous_meta"] = prev
    except (ValueError, OSError, KeyError) as e:
        print(f"e2e_time: {e}", file=sys.stderr)
        return 2
    done = {r["seq"] for r in kept}
    todo = [q for q in seqs if q not in done]

    if not a.resume:
        a.out.unlink(missing_ok=True)
    write_csv(a.out, kept)
    _write_atomic(meta_path(a.out), lambda fh: fh.write(json.dumps(meta, indent=2) + "\n"))
    if a.resume:
        print(f"resume: {len(done)} of {len(seqs)} sequences kept", flush=True)

    models = {"heavy": detect.load_model(a.device, detect.DEFAULT_MODEL),
              "light": detect.load_model(a.device, carrier_cfg["light_model"])}
    out_rows = list(kept)
    warmed = False
    with tempfile.TemporaryDirectory() as fresh_dir:
        for q in todo:
            fs = files[q]
            dets = dict(np.load(a.dets / f"{q}.npz"))
            light = dict(np.load(a.light_dets / f"{q}.npz"))
            if a.limit:
                dets, light = truncate_cache(dets, len(fs)), truncate_cache(light, len(fs))
            for f in fs:   # page cache warm, untimed
                f.read_bytes()
            if not warmed:
                warm_up(fs, dets, light, carrier_cfg, models, a.device)
                warmed = True
            ref = {}
            for arm in GATED:
                if refs[arm] is not None:
                    ref[arm] = refs[arm] / f"{q}.txt"
                else:   # a fresh untimed run on the same input
                    carrier, k = ARMS[arm]
                    rows, _ = _track(fs, carrier, k, dets, light, carrier_cfg, None)
                    ref[arm] = Path(fresh_dir) / arm / f"{q}.txt"
                    write_mot(rows, ref[arm])
            new = []
            try:
                for arm, r in run_order():
                    got = time_arm(fs, arm, dets, light, carrier_cfg, models, a.device,
                                   ref.get(arm), arm in GATED and r == 1)
                    new.append(_row(q, r, got))
            except CheckError as e:
                print(f"CHECK FAILED {q}: {e}", file=sys.stderr, flush=True)
                return 1
            out_rows += new
            write_csv(a.out, out_rows)
            print(f"done {q}: {len(new)} rows", flush=True)
    meta["end_time"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    _write_atomic(meta_path(a.out), lambda fh: fh.write(json.dumps(meta, indent=2) + "\n"))
    print(f"wrote {len(out_rows)} rows to {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
