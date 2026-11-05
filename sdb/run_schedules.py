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
import multiprocessing as mp
import resource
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
    schedule, phase, seq, data, dets_dir, runs, trig_cfg = job
    from sdb.trigger import load_trigger  # imported in worker; state never shared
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
        sch = load_trigger(Path(trig_cfg))
    rows, n_calls = run_sequence(files, dets, sch)
    write_mot(rows, run_dir(Path(runs), schedule, phase) / f"{seq}.txt")
    print(f"{schedule} p{phase} {seq}: {n_calls}/{len(files)} calls, {time.time() - t0:.0f}s",
          flush=True)
    return schedule, phase, seq, n_calls, len(files)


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
    if "trigger" in a.schedules and a.trigger_config is None:
        ap.error("--trigger-config is required with --schedules trigger")

    from sdb.evaluate import evaluate
    from sdb.trigger import config_sha256, load_trigger

    sha = ""
    if "trigger" in a.schedules:
        load_trigger(a.trigger_config)  # fail early on null tau / bad rule
        sha = config_sha256(a.trigger_config)

    jobs = []
    for sch in a.schedules:
        phases = range(16) if sch == "stride16" else [-1]
        for ph in phases:
            for seq in a.seqs:
                jobs.append((sch, ph, seq, str(a.data), str(a.dets), str(a.runs),
                             str(a.trigger_config) if a.trigger_config else None))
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
    tmp.replace(a.out)
    print(f"wrote {len(rows_out)} rows to {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
