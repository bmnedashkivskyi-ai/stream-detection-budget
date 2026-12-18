"""Run detector-call schedules (every frame, strideK x K phases for K in 8, 12, 16,
budgeted trigger, D22 oracleK) over a set of sequences and write the raw CSV that gates are
judged on. oracleK calls exactly the frames of --oracle-calls (sdb.oracle schedules.json)
under key str(K) for each sequence.

Columns: schedule,phase,seq,calls,frames,HOTA,DetA,AssA,MOTA,IDF1,IDSW,config_sha256
(phase = -1 for every/trigger/oracleK; config_sha256 only on trigger rows).
Runs directory layout: <runs>/<schedule>[_p<phase>]/<seq>.txt
Tracking jobs (schedule, phase, seq) run in spawned worker processes; each
job builds its own schedule (fresh BudgetedTrigger per sequence). TrackEval
runs in the parent per (schedule, phase) directory.

Resume (Ledger Ruling 2026-11-12): <runs>.state/ holds fingerprint.json (the run's
inputs), jobs/<schedule>_p<phase>__<seq>.json (one per finished tracking job, written by
the parent after the job's MOT file) and eval/<run dir name>.json (per-sequence metrics of
one evaluated (schedule, phase)). Without --resume the state is cleared at the start; with
--resume the fingerprint must match and finished jobs and evaluations are reused. The CSV
is the same bytes either way.

--det-score (D23): the score threshold run_sequence applies to the cached detections at calls
(default DET_SCORE 0.5 = the output before the flag existed); always in the meta (det_score)
and the resume fingerprint. --tracker kalman and the oracle schedules keep DET_SCORE only.

--eval-frames JSON --eval-gt DIR (D24; both or neither, default off = the output before the flags existed):
JSON is {seq: [1-based frame numbers, strictly increasing, within 1..N]} with every --seqs sequence; DIR holds
<seq>/gt/gt.txt and <seq>/seqinfo.ini with seqLength K = the list's length (frames renumbered 1..K). The tracker
still runs on every frame and the run dirs hold its full output; before TrackEval each tracker file is copied to
a temporary directory with only the rows of the key frames, renumbered 1..K (keyframe_rows), and scored against
DIR with seqLength K. The CSV keeps its columns: frames = N, calls over all N frames. The meta gets
eval_frames_sha256 (of the JSON bytes) and eval_gt_sha256 {seq: sha256 of DIR/<seq>/gt/gt.txt}; the fingerprint
gets eval_frames_sha256, eval_gt and eval_gt_sha256.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import multiprocessing as mp
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from sdb.track import (DET_SCORE, parse_carrier_config, parse_light_config, parse_lightb_config, parse_lights_config, parse_lkb_config,
                       parse_lkv_config, parse_sot_config, parse_sotg_config, run_sequence,
                       sot_model_sha256, stride_schedule, write_mot)

FIELDS = ["schedule", "phase", "seq", "calls", "frames", "HOTA", "DetA", "AssA",
          "MOTA", "IDF1", "IDSW", "config_sha256"]
BUDGET = 16
STRIDES = {"stride4": 4, "stride8": 8, "stride12": 12, "stride16": 16}
ORACLES = {"oracle8": 8, "oracle12": 12, "oracle16": 16}   # D22: budget k of each oracle schedule


def phases_of(schedule: str) -> list[int]:
    """Phases a schedule is run at: 0..K-1 for strideK, else [-1]."""
    return list(range(STRIDES[schedule])) if schedule in STRIDES else [-1]


def cap_violations(info: dict, budget: int) -> list[tuple]:
    """Trigger jobs whose call count exceeds 1 + (frames - 1) // budget.
    info: {(schedule, phase, seq): (calls, frames)}; returns [(seq, calls, frames)]."""
    return [(q, c, n) for (s, p, q), (c, n) in info.items()
            if s == "trigger" and c > 1 + (n - 1) // budget]


def run_dir(runs: Path, schedule: str, phase: int) -> Path:
    return runs / (schedule if phase < 0 else f"{schedule}_p{phase}")


_EMBEDDERS: dict = {}  # per worker process; the embedder is stateless


def _embedder(device: str):
    if device not in _EMBEDDERS:
        from sdb.appearance import Embedder
        _EMBEDDERS[device] = Embedder(device=device)
    return _EMBEDDERS[device]


def _per_frame(vals, ts):
    """Sum entries that share a frame index; returns one value per distinct frame."""
    acc: dict = {}
    for v, t in zip(vals, ts):
        acc[t] = acc.get(t, 0.0) + v
    return list(acc.values())


def summarize_timing(tm: dict, frames: int) -> dict:
    """Per-job timing summary. Embedding and decode entries are summed per
    frame, then mean/median are taken over all `frames` of the sequence
    (frames without any embedding count as 0). kalman_ms and flow_ms have one
    entry per frame."""
    out = {"frames": frames}
    ts = tm.get("t", [])
    for name in ("embed_ms", "decode_ms"):
        if name in tm:
            per = _per_frame(tm[name], ts)
            per += [0.0] * (frames - len(per))
            out[f"{name}_mean"] = float(np.mean(per))
            out[f"{name}_median"] = float(np.median(per))
    if "embed_ms" in tm:
        out["frames_embedded"] = len(set(ts))
    for name in ("snap_pairs", "snap_vetoed",    # D10 light carrier
                 "consist_rejected", "reacq_snapped",   # D11
                 "lk_steps", "vel_steps",               # D12 lkv carrier
                 "bg_frames", "masked_steps", "dropped_steps",           # D13 lkb carrier
                 "sot_updates", "sot_kept", "sot_inits", "sot_init_failed",   # D16 sot carrier
                 "sotg_ambiguous",                                             # D17 sotg carrier
                 "light_frames"):                                              # D18 light, lights
        # D15 lightb: the lkb counters and the D10 / D11 snap counters
        if name in tm:
            out[name] = int(tm[name])
    for name in ("kalman_ms", "flow_ms"):
        k = tm.get(name, [])
        if k:
            out[f"{name}_mean"] = float(np.mean(k))
            out[f"{name}_median"] = float(np.median(k))
    return out


def _job(job):
    (schedule, phase, seq, data, dets_dir, runs, trig_params, tracker, embed_cfg, raft, light,
     oracle_calls, det_score) = job
    import cv2
    cv2.setNumThreads(1)  # one CPU thread per worker; no oversubscription
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)  # sklearn / OpenMP too (D6 model predict)
    from sdb.trigger import BudgetedTrigger, WindowedTrigger  # imported in worker; state never shared
    t0 = time.time()
    files = sorted((Path(data) / seq / "img1").glob("*.jpg"))
    dets = dict(np.load(Path(dets_dir) / f"{seq}.npz"))
    if int(dets["n_frames"]) != len(files):
        raise RuntimeError(f"{seq}: cached {dets['n_frames']} frames, found {len(files)}")
    if schedule == "every":
        sch = stride_schedule(1)
    elif schedule in STRIDES:
        sch = stride_schedule(STRIDES[schedule], phase)
    elif schedule in ORACLES:  # D22: exactly the oracle's call frames, checked in the parent
        from sdb.oracle import calls_schedule
        sch = calls_schedule(oracle_calls)
    else:
        # parsed once in the parent; D4 params carry W
        if "theta" in trig_params:   # D6: loads the model in the worker, sha checked again
            from sdb.policy import PolicyTrigger
            sch = PolicyTrigger.from_params(trig_params)
        else:
            sch = (WindowedTrigger if "W" in trig_params else BudgetedTrigger)(**trig_params)
    timing = None
    if tracker == "raft":  # D8: cached RAFT flow, no LK; memory-mapped, read-only
        flow_dir, carrier_cfg = raft
        flow = np.load(Path(flow_dir) / f"{seq}.npy", mmap_mode="r")
        rows, n_calls = run_sequence(files, dets, sch, carrier="raft", flow=flow,
                                     carrier_cfg=carrier_cfg, det_score=det_score)
    elif tracker == "light":  # D9: LK plus the light detector's cached boxes between calls
        light_dir, carrier_cfg = light
        light_dets = dict(np.load(Path(light_dir) / f"{seq}.npz"))
        timing = {}  # D10: snap_pairs / snap_vetoed per job
        rows, n_calls = run_sequence(files, dets, sch, carrier="light", light_dets=light_dets,
                                     carrier_cfg=carrier_cfg, timing=timing, det_score=det_score)
    elif tracker in ("lightb", "lights"):  # D15: the lkb step, then the light snap; D18: the snap
        light_dir, carrier_cfg = light     # only at light_at; config in the `light` slot
        light_dets = dict(np.load(Path(light_dir) / f"{seq}.npz"))
        timing = {}  # lkb / light_frames counters and snap counters per job
        rows, n_calls = run_sequence(files, dets, sch, carrier=tracker, light_dets=light_dets,
                                     carrier_cfg=carrier_cfg, timing=timing, det_score=det_score)
    elif tracker == "lkv":  # D12: LK plus the gated detector-box velocity; the lkv config
        # travels in the `light` slot as (None, cfg)
        timing = {}
        rows, n_calls = run_sequence(files, dets, sch, carrier="lkv", carrier_cfg=light[1],
                                     timing=timing, det_score=det_score)
    elif tracker == "lkb":  # D13: LK with background-motion masking; config in the `light` slot
        timing = {}
        rows, n_calls = run_sequence(files, dets, sch, carrier="lkb", carrier_cfg=light[1],
                                     timing=timing, det_score=det_score)
    elif tracker in ("sot", "sotg"):  # D16 / D17: one OpenCV tracker per track; config in the
        timing = {}                   # `light` slot
        rows, n_calls = run_sequence(files, dets, sch, carrier=tracker, carrier_cfg=light[1],
                                     timing=timing, det_score=det_score)
    elif tracker == "kalman":
        from sdb.kalman import run_sequence_kf
        timing = {}
        signal = None
        if schedule == "trigger":
            from sdb.appearance import AppUncSignal
            signal = AppUncSignal(_embedder(embed_cfg["embed_device"]), timing=timing)
        rows, n_calls = run_sequence_kf(files, dets, sch, signal=signal, timing=timing)
    elif embed_cfg is not None and schedule == "trigger":  # D3, D4, D6: LK, signal for the trigger job only
        from sdb.appearance import AppSignal
        timing = {}
        signal = AppSignal(_embedder(embed_cfg["embed_device"]), timing=timing)
        rows, n_calls = run_sequence(files, dets, sch, signal=signal, timing=timing,
                                     det_score=det_score)
    else:
        rows, n_calls = run_sequence(files, dets, sch, det_score=det_score)
    if schedule in ORACLES and n_calls != len(oracle_calls):
        raise RuntimeError(f"{schedule} {seq}: {n_calls} calls made, {len(oracle_calls)} listed")
    write_mot(rows, run_dir(Path(runs), schedule, phase) / f"{seq}.txt")
    print(f"{schedule} p{phase} {seq}: {n_calls}/{len(files)} calls, {time.time() - t0:.0f}s",
          flush=True)
    summ = None if timing is None else {
        "schedule": schedule, "phase": phase, "seq": seq,
        **summarize_timing(timing, len(files))}
    return schedule, phase, seq, n_calls, len(files), summ


def keyframe_rows(text: str, frames) -> str:
    """MOT rows of `text` on the key frames only, frame k-th key frame renumbered to k (1-based); row order
    and every other column kept byte for byte. A key frame without tracker rows simply has none."""
    new = {f: i + 1 for i, f in enumerate(frames)}
    out = []
    for ln in text.splitlines():
        head, sep, rest = ln.partition(",")
        k = new.get(int(head))
        if k is not None:
            out.append(f"{k}{sep}{rest}\n")
    return "".join(out)


def _seq_length(ini: Path):
    """seqLength of a seqinfo.ini, or None."""
    for ln in ini.read_text().splitlines():
        k, _, v = ln.partition("=")
        if k.strip() == "seqLength":
            try:
                return int(v.strip())
            except ValueError:
                return None
    return None


def _sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git(*args, cwd=None) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True,
                          cwd=cwd).stdout


def build_meta(argv, dets_dir: Path, seqs, sha, tracker: str = "lk",
               carrier_sha: str | None = None, light_dir: Path | None = None,
               sot_models: dict | None = None, oracle_sha: str | None = None,
               det_score: float = DET_SCORE, eval_frames_sha: str | None = None,
               eval_gt: Path | None = None) -> dict:
    meta = {
        "tracker": tracker,
        "git_commit": _git("rev-parse", "HEAD").strip(),
        "git_dirty": bool(_git("status", "--porcelain").strip()),
        "argv": list(argv),
        "dets_sha256": {q: _sha_file(Path(dets_dir) / f"{q}.npz") for q in seqs},
        "config_sha256": sha or None,
        "det_score": float(det_score),  # D23: the threshold at calls; always written
        "utc_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    if carrier_sha is not None:  # D8 only; LK/Kalman meta keeps its keys
        meta["carrier_config_sha256"] = carrier_sha
    if light_dir is not None:  # D9 only: binds the CSV to the exact light caches read
        meta["light_dets_sha256"] = {q: _sha_file(Path(light_dir) / f"{q}.npz") for q in seqs}
    if sot_models is not None:  # D16 / D17 only: model file name -> sha256
        meta["sot_model_sha256"] = dict(sot_models)
    if oracle_sha is not None:  # D22 only: the --oracle-calls file read
        meta["oracle_calls_sha256"] = oracle_sha
    if eval_frames_sha is not None:  # D24 only: key-frame evaluation
        meta["eval_frames_sha256"] = eval_frames_sha
        meta["eval_gt_sha256"] = {q: _sha_file(Path(eval_gt) / q / "gt/gt.txt") for q in seqs}
    return meta


def meta_path(out: Path) -> Path:
    return out.with_name(out.name + ".meta.json")


def timing_path(out: Path) -> Path:
    return out.with_name(out.name + ".timing.json")


def state_dir(runs: Path) -> Path:
    """Resume state lives next to the runs directory, never inside it (A/B diffs runs dirs)."""
    return Path(str(runs) + ".state")


def _write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fh:
        fh.write(json.dumps(obj, indent=1) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def _read_state(path: Path):
    """A state file, or None if it is missing or unreadable (a host crash can leave it empty)."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _job_key(schedule: str, phase: int, seq: str) -> str:
    return f"{schedule}_p{phase}__{seq}"


def _fingerprint(a, seqs_sha: dict, light_sha: dict | None, trig_sha: str,
                 carrier_sha: str | None, oracle_sha: str | None = None,
                 eval_frames_sha: str | None = None) -> dict:
    """Everything a stored job or evaluation depends on. Code: the git tree ids of sdb/
    and the vendored TrackEval at HEAD plus a hash of any uncommitted diff in them."""
    code = {d: _git("rev-parse", f"HEAD:{d}").strip() for d in ("sdb", "third_party/TrackEval")}
    code["diff_sha256"] = hashlib.sha256(
        _git("diff", "HEAD", "--", "sdb", "third_party/TrackEval").encode()).hexdigest()
    code["status_sha256"] = hashlib.sha256(_git(
        "status", "--porcelain", "--untracked-files=all", "--", "sdb",
        "third_party/TrackEval").encode()).hexdigest()
    data = {}
    for q in a.seqs:  # GT and frame list the evaluation and the jobs read
        d = Path(a.data) / q
        data[q] = {f: (_sha_file(d / f) if (d / f).is_file() else None)
                   for f in ("gt/gt.txt", "seqinfo.ini")}
        data[q]["img1"] = sorted(p.name for p in (d / "img1").glob("*.jpg"))
        data[q]["img1"] = hashlib.sha256("\n".join(data[q]["img1"]).encode()).hexdigest()
    fp = {"data": str(a.data), "dets": str(a.dets), "seqs": list(a.seqs),
          "schedules": list(a.schedules), "tracker": a.tracker,
          "light_dets": None if a.light_dets is None else str(a.light_dets),
          "flow_cache": None if a.flow_cache is None else str(a.flow_cache),
          "trigger_config_sha256": trig_sha or None, "carrier_config_sha256": carrier_sha,
          "dets_sha256": seqs_sha, "light_dets_sha256": light_sha, "code": code,
          "data_sha256": data, "det_score": float(a.det_score)}
    if oracle_sha is not None:  # D22 only; other runs keep their fingerprint keys
        fp["oracle_calls_sha256"] = oracle_sha
    if eval_frames_sha is not None:  # D24 only; other runs keep their fingerprint keys
        fp["eval_frames_sha256"] = eval_frames_sha
        fp["eval_gt"] = str(a.eval_gt)
        fp["eval_gt_sha256"] = {q: {f: _sha_file(Path(a.eval_gt) / q / f)
                                    for f in ("gt/gt.txt", "seqinfo.ini")} for q in a.seqs}
    return fp


def evaluate_key_frames(evaluate, eval_gt: Path, rdir: Path, eval_frames: dict) -> dict:
    """D24: TrackEval on the key frames of every sequence (rows filtered and renumbered into a temporary
    directory, never into the run dir) against the GT tree eval_gt with seqLength K. Also sdb.rescore (D25)."""
    with tempfile.TemporaryDirectory(prefix=f"kf_{rdir.name}_") as td:
        for q, kf in eval_frames.items():
            (Path(td) / f"{q}.txt").write_text(keyframe_rows((rdir / f"{q}.txt").read_text(), kf))
        return evaluate(eval_gt, Path(td), {q: len(kf) for q, kf in eval_frames.items()})


def metric_cells(metrics: dict) -> dict:
    """CSV cells of one sequence's metrics (floats as repr, IDSW as int); shared with sdb.rescore."""
    return {m: repr(v) if isinstance(v, float) else v for m, v in metrics.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--dets", type=Path, required=True)
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--schedules", nargs="+", default=["every", "stride16", "trigger"],
                    choices=["every", "stride4", "stride8", "stride12", "stride16", "trigger",
                             *ORACLES])
    ap.add_argument("--trigger-config", type=Path)
    ap.add_argument("--oracle-calls", type=Path,
                    help="oracleK: sdb.oracle schedules.json, {K: {seq: [call frames]}}")
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="CSV")
    ap.add_argument("--tracker", choices=["lk", "kalman", "raft", "light", "lkv", "lkb", "lightb",
                                          "lights", "sot", "sotg"],
                    default="lk")
    ap.add_argument("--flow-cache", type=Path,
                    help="raft: directory <flow>/<split>/s<scale>_u<updates> of <seq>.npy caches")
    ap.add_argument("--carrier-config", type=Path,
                    help="raft: D8 carrier config JSON; light: D9 config JSON; lightb: D15 config JSON; lights: D18 config JSON; "
                         "sot: D16 config JSON; sotg: D17 config JSON")
    ap.add_argument("--light-dets", type=Path,
                    help="light, lightb, lights: directory of <seq>.npz light-detector caches (sdb.detect --model ...)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--det-score", type=float, default=DET_SCORE,
                    help="score threshold for detections at calls (D23; default DET_SCORE)")
    ap.add_argument("--eval-frames", type=Path,
                    help="D24: key frames JSON {seq: [frame numbers]}; score only those, renumbered 1..K")
    ap.add_argument("--eval-gt", type=Path,
                    help="D24 (with --eval-frames): GT tree <seq>/gt/gt.txt, seqinfo.ini seqLength K")
    ap.add_argument("--resume", action="store_true",
                    help="reuse finished tracking jobs and evaluations from <runs>.state "
                         "(inputs must match the stored fingerprint)")
    a = ap.parse_args(argv)
    if len(set(a.seqs)) != len(a.seqs):
        ap.error("duplicate names in --seqs")
    if not 0.0 < a.det_score <= 1.0:  # also rejects nan
        ap.error(f"--det-score must be in (0, 1], got {a.det_score}")
    if a.tracker == "kalman" and a.det_score != DET_SCORE:
        ap.error(f"--det-score is fixed at {DET_SCORE} for --tracker kalman")
    if any(q in ORACLES for q in a.schedules) and a.det_score != DET_SCORE:
        ap.error(f"--det-score is fixed at {DET_SCORE} with oracle8/oracle12/oracle16 "
                 "(the oracle tables were made at DET_SCORE)")
    if "trigger" in a.schedules and a.trigger_config is None:
        ap.error("--trigger-config is required with --schedules trigger")
    oracle_calls, oracle_sha = {}, None   # (schedule, seq) -> call frames
    if any(q in ORACLES for q in a.schedules):
        if a.oracle_calls is None:
            ap.error("--oracle-calls is required with --schedules oracle8/oracle12/oracle16")
        if a.tracker != "lk":
            ap.error("oracle8/oracle12/oracle16 are defined for --tracker lk only")
        try:
            raw = a.oracle_calls.read_bytes()
            calls = json.loads(raw)
        except (OSError, ValueError) as e:
            ap.error(f"--oracle-calls: {e}")
        oracle_sha = hashlib.sha256(raw).hexdigest()
        for sch in (q for q in a.schedules if q in ORACLES):
            per = calls.get(str(ORACLES[sch])) if isinstance(calls, dict) else None
            if not isinstance(per, dict):
                ap.error(f"--oracle-calls has no budget {ORACLES[sch]} for {sch}")
            for q in a.seqs:
                if q not in per:
                    ap.error(f"--oracle-calls has no sequence {q} for budget {ORACLES[sch]}")
                lst, n_q = per[q], len(list((a.data / q / "img1").glob("*.jpg")))
                if (not isinstance(lst, list) or not lst
                        or any(type(c) is not int for c in lst)
                        or lst[0] != 1 or any(b <= x for x, b in zip(lst, lst[1:]))
                        or lst[-1] > n_q):
                    ap.error(f"--oracle-calls {ORACLES[sch]}/{q}: call list must be strictly "
                             f"increasing ints, first 1, last <= {n_q} (the frame count)")
                oracle_calls[(sch, q)] = [int(c) for c in per[q]]
    elif a.oracle_calls is not None:
        ap.error("--oracle-calls is only for --schedules oracle8/oracle12/oracle16")
    eval_frames, eval_sha = None, None   # D24: {seq: key frames}, sha256 of the JSON bytes
    if (a.eval_frames is None) != (a.eval_gt is None):
        ap.error("--eval-frames and --eval-gt go together")
    if a.eval_frames is not None:
        try:
            raw = a.eval_frames.read_bytes()
            kf = json.loads(raw)
        except (OSError, ValueError) as e:
            ap.error(f"--eval-frames: {e}")
        if not isinstance(kf, dict):
            ap.error("--eval-frames: not a JSON object {seq: [frame numbers]}")
        eval_frames, eval_sha = {}, hashlib.sha256(raw).hexdigest()
        for q in a.seqs:
            if q not in kf:
                ap.error(f"--eval-frames has no sequence {q}")
            lst, n_q = kf[q], len(list((a.data / q / "img1").glob("*.jpg")))
            if (not isinstance(lst, list) or not lst or any(type(c) is not int for c in lst)
                    or lst[0] < 1 or any(b <= x for x, b in zip(lst, lst[1:])) or lst[-1] > n_q):
                ap.error(f"--eval-frames {q}: key frames must be strictly increasing ints in 1..{n_q} "
                         "(the frame count), at least one")
            gt, ini = a.eval_gt / q / "gt/gt.txt", a.eval_gt / q / "seqinfo.ini"
            if not gt.is_file():
                ap.error(f"--eval-gt: {gt} missing")
            if not ini.is_file():
                ap.error(f"--eval-gt: {ini} missing")
            try:
                k_ini = _seq_length(ini)
            except (OSError, UnicodeDecodeError) as e:
                ap.error(f"--eval-gt: {ini} unreadable: {e}")
            if k_ini != len(lst):
                ap.error(f"--eval-gt: {ini} seqLength {k_ini} != {len(lst)} key frames")
            eval_frames[q] = list(lst)

    raft, light, carrier_sha = None, None, None
    if a.tracker == "raft":
        if a.flow_cache is None or a.carrier_config is None:
            ap.error("--tracker raft needs --flow-cache and --carrier-config")
        if "trigger" in a.schedules:
            ap.error("--tracker raft supports every/stride4/stride8/stride12/stride16 only")
        try:
            carrier_cfg, carrier_sha = parse_carrier_config(a.carrier_config)
        except (ValueError, OSError) as e:
            ap.error(str(e))
        from sdb.flow import cache_dir_name
        want = cache_dir_name(carrier_cfg["flow_scale"], carrier_cfg["num_flow_updates"])
        if a.flow_cache.name != want:
            ap.error(f"--flow-cache directory {a.flow_cache.name!r} does not match the carrier "
                     f"config (want {want!r})")
        raft = (str(a.flow_cache), carrier_cfg)
    elif a.tracker in ("light", "lightb", "lights"):
        if a.light_dets is None or a.carrier_config is None:
            ap.error(f"--tracker {a.tracker} needs --light-dets and --carrier-config")
        if "trigger" in a.schedules:
            ap.error(f"--tracker {a.tracker} supports every/stride4/stride8/stride12/stride16 only")
        if a.flow_cache is not None:
            ap.error("--flow-cache is only for --tracker raft")
        parse = {"light": parse_light_config, "lightb": parse_lightb_config,
                 "lights": parse_lights_config}[a.tracker]
        try:
            carrier_cfg, carrier_sha = parse(a.carrier_config)
        except (ValueError, OSError) as e:
            ap.error(str(e))
        if a.tracker == "lights":  # D18: every light_at offset must fall inside each stride interval
            bad = [q for q in a.schedules if q not in STRIDES or max(carrier_cfg["light_at"]) >= STRIDES[q]]
            if bad:
                ap.error(f"--tracker lights: light_at {carrier_cfg['light_at']} needs stride schedules longer "
                         f"than its largest offset; not {', '.join(bad)}")
        light = (str(a.light_dets), carrier_cfg)
    elif a.tracker == "lkv":
        if a.carrier_config is None:
            ap.error("--tracker lkv needs --carrier-config")
        if "trigger" in a.schedules:
            ap.error("--tracker lkv supports every/stride4/stride8/stride12/stride16 only")
        if a.flow_cache is not None:
            ap.error("--flow-cache is only for --tracker raft")
        try:
            carrier_cfg, carrier_sha = parse_lkv_config(a.carrier_config)
        except (ValueError, OSError) as e:
            ap.error(str(e))
        light = (None, carrier_cfg)   # job slot shared with light; no light cache for lkv
    elif a.tracker == "lkb":
        if a.carrier_config is None:
            ap.error("--tracker lkb needs --carrier-config")
        if "trigger" in a.schedules:
            ap.error("--tracker lkb supports every/stride4/stride8/stride12/stride16 only")
        if a.flow_cache is not None:
            ap.error("--flow-cache is only for --tracker raft")
        try:
            carrier_cfg, carrier_sha = parse_lkb_config(a.carrier_config)
        except (ValueError, OSError) as e:
            ap.error(str(e))
        light = (None, carrier_cfg)   # job slot shared with light; no light cache for lkb
    elif a.tracker in ("sot", "sotg"):
        if a.carrier_config is None:
            ap.error(f"--tracker {a.tracker} needs --carrier-config")
        if "trigger" in a.schedules:
            ap.error(f"--tracker {a.tracker} supports every/stride4/stride8/stride12/stride16 only")
        if a.flow_cache is not None:
            ap.error("--flow-cache is only for --tracker raft")
        parse = parse_sot_config if a.tracker == "sot" else parse_sotg_config
        try:
            carrier_cfg, carrier_sha = parse(a.carrier_config)
        except (ValueError, OSError) as e:
            ap.error(str(e))
        light = (None, carrier_cfg)   # job slot shared with light; no light cache for sot / sotg
    elif a.flow_cache is not None or a.carrier_config is not None:
        ap.error("--flow-cache/--carrier-config are only for --tracker raft, light, lkv, lkb, "
                 "lightb, lights, sot or sotg")
    if a.light_dets is not None and a.tracker not in ("light", "lightb", "lights"):
        ap.error("--light-dets is only for --tracker light, lightb or lights")

    from sdb.evaluate import evaluate
    from sdb.trigger import D2_RULE, parse_trigger_config_rule, split_trigger_params

    sha, trig_params, embed_cfg = "", None, None
    if "trigger" in a.schedules:
        # Parsed once, here; workers get the parameters, never the file. The
        # sha is of the bytes that were parsed. Fails early on null tau etc.
        trig_params, sha, rule = parse_trigger_config_rule(a.trigger_config)
        want = "kalman" if rule == D2_RULE else "lk"  # D1, D3, D4 and D6 rules run on LK
        if a.tracker != want:
            ap.error(f"rule {rule} needs --tracker {want}, got {a.tracker}")
        trig_params, embed_cfg = split_trigger_params(trig_params)
    if raft is not None:  # every cache must match its sequence's frame count, before any job
        for q in a.seqs:
            n = len(list((a.data / q / "img1").glob("*.jpg")))
            fp = a.flow_cache / f"{q}.npy"
            if not fp.is_file():
                raise RuntimeError(f"flow cache missing: {fp}")
            tp = a.flow_cache / f"{q}.timing.json"
            if not tp.is_file():
                raise RuntimeError(f"flow cache timing file missing: {tp}")
            ti = json.loads(tp.read_text())
            if (ti.get("scale") != carrier_cfg["flow_scale"]
                    or ti.get("updates") != carrier_cfg["num_flow_updates"] or ti.get("limit")):
                raise RuntimeError(f"flow cache {tp}: scale/updates/limit {ti.get('scale')}/"
                                   f"{ti.get('updates')}/{ti.get('limit')} do not match the carrier "
                                   f"config or the cache is a partial (--limit) cache")
            shp = np.load(fp, mmap_mode="r").shape
            if len(shp) != 4 or shp[0] != n - 1 or shp[1] != 2:
                raise RuntimeError(f"flow cache {fp} has shape {shp}, want ({n - 1}, 2, H, W)")
    if light is not None and a.tracker in ("light", "lightb", "lights"):  # every light cache must match its sequence and the config's model
        for q in a.seqs:
            n = len(list((a.data / q / "img1").glob("*.jpg")))
            fp = a.light_dets / f"{q}.npz"
            if not fp.is_file():
                raise RuntimeError(f"light cache missing: {fp}")
            with np.load(fp) as z:
                nf = int(z["n_frames"])
                got = str(z["model"]) if "model" in z.files else None
            if nf != n:
                raise RuntimeError(f"light cache {fp}: n_frames {nf}, "
                                   f"sequence has {n} frames")
            if got != carrier_cfg["light_model"]:
                raise RuntimeError(f"light cache {fp}: model {got!r} != config light_model "
                                   f"{carrier_cfg['light_model']!r}")
    for stale in (a.out, meta_path(a.out), timing_path(a.out)):  # only after validation
        stale.unlink(missing_ok=True)
    st = state_dir(a.runs)
    fp = _fingerprint(a, {q: _sha_file(a.dets / f"{q}.npz") for q in a.seqs},
                      None if light is None or a.tracker not in ("light", "lightb", "lights") else
                      {q: _sha_file(a.light_dets / f"{q}.npz") for q in a.seqs},
                      sha, carrier_sha, oracle_sha, eval_sha)
    if a.resume:
        fpf = st / "fingerprint.json"
        if not fpf.is_file():
            ap.error(f"--resume: no state at {st}")
        if json.loads(fpf.read_text()) != json.loads(json.dumps(fp)):
            ap.error(f"--resume: inputs differ from the stored fingerprint {fpf}")
    if not a.resume:
        (st / "fingerprint.json").unlink(missing_ok=True)  # first: a half-removed state never resumes
        shutil.rmtree(st, ignore_errors=True)
        _write_json_atomic(st / "fingerprint.json", fp)
    raw_argv = list(sys.argv if argv is None else ["run_schedules", *argv])

    jobs = []
    for sch in a.schedules:
        for ph in phases_of(sch):
            for seq in a.seqs:
                jobs.append((sch, ph, seq, str(a.data), str(a.dets), str(a.runs),
                             trig_params, a.tracker, embed_cfg, raft, light,
                             oracle_calls.get((sch, seq)), a.det_score))
    finished = {}  # (schedule, phase, seq) -> _job result, stored or fresh
    for j in jobs:
        f = st / "jobs" / f"{_job_key(*j[:3])}.json"
        r = _read_state(f) if a.resume else None
        mot = run_dir(a.runs, j[0], j[1]) / f"{j[2]}.txt"
        if r is not None and mot.is_file() and _sha_file(mot) == r.get("mot_sha256"):
            finished[tuple(j[:3])] = (r["schedule"], r["phase"], r["seq"], r["calls"],
                                      r["frames"], r["timing"])
        elif a.resume:
            f.unlink(missing_ok=True)  # unreadable, or its tracker file is gone or differs
    todo = [j for j in jobs if tuple(j[:3]) not in finished]
    if a.resume:
        print(f"resume: {len(jobs) - len(todo)} of {len(jobs)} tracking jobs stored", flush=True)
    if todo:
        ctx = mp.get_context("spawn")
        with ctx.Pool(a.workers) as pool:
            for r in pool.imap_unordered(_job, todo, chunksize=1):
                s_, p_, q_, c_, n_, t_ = r
                mot = run_dir(a.runs, s_, p_) / f"{q_}.txt"
                _fsync_file(mot)  # data on disk before the marker that vouches for it
                _write_json_atomic(st / "jobs" / f"{_job_key(s_, p_, q_)}.json",
                                   {"schedule": s_, "phase": p_, "seq": q_, "calls": c_,
                                    "frames": n_, "timing": t_, "mot_sha256": _sha_file(mot)})
                finished[(s_, p_, q_)] = r
    done = [finished[tuple(j[:3])] for j in jobs]  # job order, as pool.map gave it
    peak_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    print(f"peak worker RSS (max over workers): {peak_kb / 1024:.0f} MiB", flush=True)
    info = {(s, p, q): (c, n) for s, p, q, c, n, _ in done}

    # Hard cap on trigger calls, checked before anything is written to --out.
    cap_budget = trig_params["budget"] if trig_params is not None else BUDGET
    bad = cap_violations(info, cap_budget)
    if bad:
        for q, c, n in bad:
            print(f"CAP VIOLATION {q}: {c} calls > {1 + (n - 1) // cap_budget} (n={n})",
                  file=sys.stderr)
        return 2

    rows_out = []
    for sch in a.schedules:
        for ph in phases_of(sch):
            frames = {q: info[(sch, ph, q)][1] for q in a.seqs}
            ef = st / "eval" / f"{run_dir(a.runs, sch, ph).name}.json"
            mots = {q: _sha_file(run_dir(a.runs, sch, ph) / f"{q}.txt") for q in a.seqs}
            stored = _read_state(ef) if a.resume else None
            if stored is not None and stored.get("mot_sha256") == mots:
                res = stored["metrics"]
                print(f"stored evaluation {sch} p{ph}", flush=True)
            else:
                res = (evaluate(a.data, run_dir(a.runs, sch, ph), frames) if eval_frames is None
                       else evaluate_key_frames(evaluate, a.eval_gt, run_dir(a.runs, sch, ph), eval_frames))
                _write_json_atomic(ef, {"mot_sha256": mots,
                                        "metrics": {q: res[q] for q in a.seqs}})
            for q in a.seqs:
                rows_out.append({"schedule": sch, "phase": ph, "seq": q,
                                 "calls": info[(sch, ph, q)][0], "frames": frames[q],
                                 **metric_cells(res[q]),
                                 "config_sha256": sha if sch == "trigger" else ""})
            print(f"evaluated {sch} p{ph}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows_out)
    mtmp = meta_path(a.out).with_suffix(".tmp")
    meta = build_meta(raw_argv, a.dets, a.seqs, sha, a.tracker, carrier_sha,
                      a.light_dets if a.tracker in ("light", "lightb", "lights") else None,
                      sot_model_sha256(carrier_cfg["model"]) if a.tracker in ("sot", "sotg")
                      else None, oracle_sha, a.det_score, eval_sha, a.eval_gt)
    if a.resume:
        meta["resumed"] = True
    mtmp.write_text(json.dumps(meta, indent=2) + "\n")
    if any(d[5] is not None for d in done):  # timings never enter the CSV
        timing_path(a.out).write_text(json.dumps(
            {"tracker": a.tracker, "jobs": [d[5] for d in done if d[5] is not None]}, indent=2) + "\n")
    mtmp.replace(meta_path(a.out))  # files land back to back
    tmp.replace(a.out)
    print(f"wrote {len(rows_out)} rows to {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
