"""Run detector-call schedules (every frame, stride 16 x 16 phases, budgeted
trigger) over a set of sequences and write the raw CSV that gates are judged on.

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

from sdb.track import run_sequence, stride_schedule, write_mot

FIELDS = ["schedule", "phase", "seq", "calls", "frames", "HOTA", "DetA", "AssA",
          "MOTA", "IDF1", "IDSW", "config_sha256"]
BUDGET = 16


def run_dir(runs: Path, schedule: str, phase: int) -> Path:
    return runs / (schedule if phase < 0 else f"{schedule}_p{phase}")


def _job(job):
    schedule, phase, seq, data, dets_dir, runs, trig_params = job
    import cv2
    cv2.setNumThreads(1)  # one CPU thread per worker; no oversubscription
    from sdb.trigger import BudgetedTrigger  # imported in worker; state never shared
    t0 = time.time()
    files = sorted((Path(data) / seq / "img1").glob("*.jpg"))
    dets = dict(np.load(Path(dets_dir) / f"{seq}.npz"))
    if int(dets["n_frames"]) != len(files):
        raise RuntimeError(f"{seq}: cached {dets['n_frames']} frames, found {len(files)}")
    if schedule == "every":
        sch = stride_schedule(1)
    elif schedule == "stride16":
        sch = stride_schedule(BUDGET, phase)
    else:
        sch = BudgetedTrigger(**trig_params)  # parsed once in the parent
    rows, n_calls = run_sequence(files, dets, sch)
    write_mot(rows, run_dir(Path(runs), schedule, phase) / f"{seq}.txt")
    print(f"{schedule} p{phase} {seq}: {n_calls}/{len(files)} calls, {time.time() - t0:.0f}s",
          flush=True)
    return schedule, phase, seq, n_calls, len(files)


def _sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git(*args, cwd=None) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True,
                          cwd=cwd).stdout


def build_meta(argv, dets_dir: Path, seqs, sha) -> dict:
    return {
        "git_commit": _git("rev-parse", "HEAD").strip(),
        "git_dirty": bool(_git("status", "--porcelain").strip()),
        "argv": list(argv),
        "dets_sha256": {q: _sha_file(Path(dets_dir) / f"{q}.npz") for q in seqs},
        "config_sha256": sha or None,
        "utc_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def meta_path(out: Path) -> Path:
    return out.with_name(out.name + ".meta.json")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--dets", type=Path, required=True)
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--schedules", nargs="+", default=["every", "stride16", "trigger"],
                    choices=["every", "stride16", "trigger"])
    ap.add_argument("--trigger-config", type=Path)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="CSV")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if len(set(a.seqs)) != len(a.seqs):
        ap.error("duplicate names in --seqs")
    if "trigger" in a.schedules and a.trigger_config is None:
        ap.error("--trigger-config is required with --schedules trigger")

    from sdb.evaluate import evaluate
    from sdb.trigger import parse_trigger_config

    for stale in (a.out, meta_path(a.out)):
        stale.unlink(missing_ok=True)
    sha, trig_params = "", None
    if "trigger" in a.schedules:
        # Parsed once, here; workers get the parameters, never the file. The
        # sha is of the bytes that were parsed. Fails early on null tau etc.
        trig_params, sha = parse_trigger_config(a.trigger_config)
    raw_argv = list(sys.argv if argv is None else ["run_schedules", *argv])

    jobs = []
    for sch in a.schedules:
        phases = range(16) if sch == "stride16" else [-1]
        for ph in phases:
            for seq in a.seqs:
                jobs.append((sch, ph, seq, str(a.data), str(a.dets), str(a.runs),
                             trig_params))
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers) as pool:
        done = pool.map(_job, jobs, chunksize=1)
    peak_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    print(f"peak worker RSS (max over workers): {peak_kb / 1024:.0f} MiB", flush=True)
    info = {(s, p, q): (c, n) for s, p, q, c, n in done}

    # Hard cap on trigger calls, checked before anything is written to --out.
    bad = [(q, c, n) for (s, p, q), (c, n) in info.items()
           if s == "trigger" and c > 1 + (n - 1) // BUDGET]
    if bad:
        for q, c, n in bad:
            print(f"CAP VIOLATION {q}: {c} calls > {1 + (n - 1) // BUDGET} (n={n})",
                  file=sys.stderr)
        return 2

    rows_out = []
    for sch in a.schedules:
        for ph in (range(16) if sch == "stride16" else [-1]):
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
    mtmp.write_text(json.dumps(build_meta(raw_argv, a.dets, a.seqs, sha), indent=2) + "\n")
    mtmp.replace(meta_path(a.out))  # both files land back to back
    tmp.replace(a.out)
    print(f"wrote {len(rows_out)} rows to {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
