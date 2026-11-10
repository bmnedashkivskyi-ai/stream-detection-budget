"""Run detector-call schedules (every frame, strideK x K phases for K in 8, 12, 16,
budgeted trigger) over a set of sequences and write the raw CSV that gates are judged on.

Columns: schedule,phase,seq,calls,frames,HOTA,DetA,AssA,MOTA,IDF1,IDSW,config_sha256
(phase = -1 for every/trigger; config_sha256 only on trigger rows).
Runs directory layout: <runs>/<schedule>[_p<phase>]/<seq>.txt
Tracking jobs (schedule, phase, seq) run in spawned worker processes; each
job builds its own schedule (fresh BudgetedTrigger per sequence). TrackEval
runs in the parent per (schedule, phase) directory.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import multiprocessing as mp
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from sdb.track import parse_carrier_config, parse_light_config, run_sequence, stride_schedule, write_mot

FIELDS = ["schedule", "phase", "seq", "calls", "frames", "HOTA", "DetA", "AssA",
          "MOTA", "IDF1", "IDSW", "config_sha256"]
BUDGET = 16
STRIDES = {"stride8": 8, "stride12": 12, "stride16": 16}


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
    for name in ("snap_pairs", "snap_vetoed"):   # D10 light carrier
        if name in tm:
            out[name] = int(tm[name])
    for name in ("kalman_ms", "flow_ms"):
        k = tm.get(name, [])
        if k:
            out[f"{name}_mean"] = float(np.mean(k))
            out[f"{name}_median"] = float(np.median(k))
    return out


def _job(job):
    schedule, phase, seq, data, dets_dir, runs, trig_params, tracker, embed_cfg, raft, light = job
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
                                     carrier_cfg=carrier_cfg)
    elif tracker == "light":  # D9: LK plus the light detector's cached boxes between calls
        light_dir, carrier_cfg = light
        light_dets = dict(np.load(Path(light_dir) / f"{seq}.npz"))
        timing = {}  # D10: snap_pairs / snap_vetoed per job
        rows, n_calls = run_sequence(files, dets, sch, carrier="light", light_dets=light_dets,
                                     carrier_cfg=carrier_cfg, timing=timing)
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
        rows, n_calls = run_sequence(files, dets, sch, signal=signal, timing=timing)
    else:
        rows, n_calls = run_sequence(files, dets, sch)
    write_mot(rows, run_dir(Path(runs), schedule, phase) / f"{seq}.txt")
    print(f"{schedule} p{phase} {seq}: {n_calls}/{len(files)} calls, {time.time() - t0:.0f}s",
          flush=True)
    summ = None if timing is None else {
        "schedule": schedule, "phase": phase, "seq": seq,
        **summarize_timing(timing, len(files))}
    return schedule, phase, seq, n_calls, len(files), summ


def _sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git(*args, cwd=None) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True,
                          cwd=cwd).stdout


def build_meta(argv, dets_dir: Path, seqs, sha, tracker: str = "lk",
               carrier_sha: str | None = None, light_dir: Path | None = None) -> dict:
    meta = {
        "tracker": tracker,
        "git_commit": _git("rev-parse", "HEAD").strip(),
        "git_dirty": bool(_git("status", "--porcelain").strip()),
        "argv": list(argv),
        "dets_sha256": {q: _sha_file(Path(dets_dir) / f"{q}.npz") for q in seqs},
        "config_sha256": sha or None,
        "utc_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    if carrier_sha is not None:  # D8 only; LK/Kalman meta keeps its keys
        meta["carrier_config_sha256"] = carrier_sha
    if light_dir is not None:  # D9 only: binds the CSV to the exact light caches read
        meta["light_dets_sha256"] = {q: _sha_file(Path(light_dir) / f"{q}.npz") for q in seqs}
    return meta


def meta_path(out: Path) -> Path:
    return out.with_name(out.name + ".meta.json")


def timing_path(out: Path) -> Path:
    return out.with_name(out.name + ".timing.json")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--dets", type=Path, required=True)
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--schedules", nargs="+", default=["every", "stride16", "trigger"],
                    choices=["every", "stride8", "stride12", "stride16", "trigger"])
    ap.add_argument("--trigger-config", type=Path)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="CSV")
    ap.add_argument("--tracker", choices=["lk", "kalman", "raft", "light"], default="lk")
    ap.add_argument("--flow-cache", type=Path,
                    help="raft: directory <flow>/<split>/s<scale>_u<updates> of <seq>.npy caches")
    ap.add_argument("--carrier-config", type=Path, help="raft: D8 carrier config JSON; light: D9 config JSON")
    ap.add_argument("--light-dets", type=Path,
                    help="light: directory of <seq>.npz light-detector caches (sdb.detect --model ...)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if len(set(a.seqs)) != len(a.seqs):
        ap.error("duplicate names in --seqs")
    if "trigger" in a.schedules and a.trigger_config is None:
        ap.error("--trigger-config is required with --schedules trigger")

    raft, light, carrier_sha = None, None, None
    if a.tracker == "raft":
        if a.flow_cache is None or a.carrier_config is None:
            ap.error("--tracker raft needs --flow-cache and --carrier-config")
        if "trigger" in a.schedules:
            ap.error("--tracker raft supports every/stride8/stride12/stride16 only")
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
    elif a.tracker == "light":
        if a.light_dets is None or a.carrier_config is None:
            ap.error("--tracker light needs --light-dets and --carrier-config")
        if "trigger" in a.schedules:
            ap.error("--tracker light supports every/stride8/stride12/stride16 only")
        if a.flow_cache is not None:
            ap.error("--flow-cache is only for --tracker raft")
        try:
            carrier_cfg, carrier_sha = parse_light_config(a.carrier_config)
        except (ValueError, OSError) as e:
            ap.error(str(e))
        light = (str(a.light_dets), carrier_cfg)
    elif a.flow_cache is not None or a.carrier_config is not None:
        ap.error("--flow-cache/--carrier-config are only for --tracker raft or light")
    if a.light_dets is not None and a.tracker != "light":
        ap.error("--light-dets is only for --tracker light")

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
    if light is not None:  # every light cache must match its sequence and the config's model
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
    raw_argv = list(sys.argv if argv is None else ["run_schedules", *argv])

    jobs = []
    for sch in a.schedules:
        for ph in phases_of(sch):
            for seq in a.seqs:
                jobs.append((sch, ph, seq, str(a.data), str(a.dets), str(a.runs),
                             trig_params, a.tracker, embed_cfg, raft, light))
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers) as pool:
        done = pool.map(_job, jobs, chunksize=1)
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
            res = evaluate(a.data, run_dir(a.runs, sch, ph), frames)
            for q in a.seqs:
                rows_out.append({"schedule": sch, "phase": ph, "seq": q,
                                 "calls": info[(sch, ph, q)][0], "frames": frames[q],
                                 **{m: repr(v) if isinstance(v, float) else v
                                    for m, v in res[q].items()},
                                 "config_sha256": sha if sch == "trigger" else ""})
            print(f"evaluated {sch} p{ph}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows_out)
    mtmp = meta_path(a.out).with_suffix(".tmp")
    mtmp.write_text(json.dumps(build_meta(raw_argv, a.dets, a.seqs, sha, a.tracker, carrier_sha,
                                                   a.light_dets if light is not None else None), indent=2) + "\n")
    if any(d[5] is not None for d in done):  # timings never enter the CSV
        timing_path(a.out).write_text(json.dumps(
            {"tracker": a.tracker, "jobs": [d[5] for d in done if d[5] is not None]}, indent=2) + "\n")
    mtmp.replace(meta_path(a.out))  # files land back to back
    tmp.replace(a.out)
    print(f"wrote {len(rows_out)} rows to {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
