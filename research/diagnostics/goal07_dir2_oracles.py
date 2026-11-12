"""Goal 07 direction 2, Task 3: oracle bounds O1-O5 on D10 (exploratory, dev GT picks; bounds,
not reachable).

Replays D10 (configs/d10_attempt01.json, stride12 at phases 0, 4, 8) on the 45 SportsMOT train
sequences with each oracle snap_hook of goal07_dir2_lib. The own person map is built online
(goal07_dir2_lib.OnlineOwn) because an oracle's boxes can change association at later calls;
after each run it is checked against own_person(rows). Tracker files go to
<runs>/<oracle>/stride12_p<phase>/<seq>.txt; TrackEval scores them as
research/diagnostics/d10_error_decomp.py does; --out gets one row per (oracle, phase, seq).
Prints the means over sequences of per-sequence phase means for LK s8 (8 phases) and D10 s12
(the same phases, the reference row; both from research/diagnostics/d10_error_decomp.csv) and
each oracle, and the paired differences against LK s8 and against D10.

Run: .venv/bin/python research/diagnostics/goal07_dir2_oracles.py --runs runs/goal07_dir2/oracles_A \
         --out research/diagnostics/goal07_dir2_oracles_A.csv   (4 workers)
"""
from __future__ import annotations

import argparse
import configparser
import csv
import statistics as st
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import goal07_dir2_lib as lib  # noqa: E402

DATA = ROOT / "data/sportsmot/train"
DETS = ROOT / "runs/dets/sportsmot_train"
LIGHT = ROOT / "runs/dets_light/sportsmot_train"
CFG = ROOT / "configs/d10_attempt01.json"
DECOMP = ROOT / "research/diagnostics/d10_error_decomp.csv"
PHASES = (0, 4, 8)
K = 12
FIELDS = ["HOTA", "DetA", "DetRe", "DetPr", "LocA", "AssA", "MOTA", "CLR_TP", "CLR_FN", "CLR_FP",
          "IDSW", "GT"]
SHOW = ("HOTA", "DetA", "MOTA", "IDSW")


def _job(job):
    oracle, phase, seq, runs = job
    import cv2
    cv2.setNumThreads(1)
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    from sdb.track import parse_light_config, run_sequence, stride_schedule, write_mot
    t0 = time.time()
    cfg, _ = parse_light_config(CFG)
    files = sorted((DATA / seq / "img1").glob("*.jpg"))
    dets = dict(np.load(DETS / f"{seq}.npz"))
    light = dict(np.load(LIGHT / f"{seq}.npz"))
    if int(dets["n_frames"]) != len(files):
        raise RuntimeError(f"{seq}: cached {dets['n_frames']} frames, found {len(files)}")
    gt = lib.load_gt(DATA / seq / "gt" / "gt.txt")
    calls = lib.call_frames(len(files), K, phase)
    own = lib.OnlineOwn(gt, calls)
    rows, _ = run_sequence(files, dets, stride_schedule(K, phase), carrier="light",
                           light_dets=light, carrier_cfg=cfg, signal=own,
                           snap_hook=lib.make_oracle(oracle, gt, own))
    write_mot(rows, Path(runs) / oracle / f"stride12_p{phase}" / f"{seq}.txt")
    off = lib.own_person(rows, gt, calls)
    callset = set(calls)
    bad = [(int(t), int(i)) for t, i, *_ in rows
           if t not in callset and own.get((int(i), int(t))) != off.get((int(i), int(t)))]
    assert not bad, f"{oracle} p{phase} {seq}: online own person differs at {bad[:5]}"
    print(f"{oracle} p{phase} {seq}: {time.time() - t0:.0f}s", flush=True)
    return oracle, phase, seq


def _seq_info(seqs):
    out = {}
    for q in seqs:
        c = configparser.ConfigParser()
        c.read(DATA / q / "seqinfo.ini")
        out[q] = int(c["Sequence"]["seqLength"])
    return out


def score(task):
    """TrackEval HOTA + CLEAR of one <runs>/<oracle>/stride12_p<phase> folder, as d10_error_decomp."""
    oracle, ph, seqs, runs = task
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    import sdb.evaluate  # noqa: F401  (restores numpy aliases TrackEval needs)
    import trackeval
    folder = Path(runs) / oracle / f"stride12_p{ph}"
    ev = trackeval.Evaluator.get_default_eval_config()
    ev.update(USE_PARALLEL=False, PRINT_RESULTS=False, PRINT_CONFIG=False, TIME_PROGRESS=False,
              OUTPUT_SUMMARY=False, OUTPUT_DETAILED=False, PLOT_CURVES=False,
              DISPLAY_LESS_PROGRESS=True)
    ds = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds.update(GT_FOLDER=str(DATA), TRACKERS_FOLDER=str(folder), OUTPUT_FOLDER=str(folder / "_eval"),
              SKIP_SPLIT_FOL=True, TRACKERS_TO_EVAL=[""], TRACKER_SUB_FOLDER="",
              SEQ_INFO=_seq_info(seqs), BENCHMARK="MOT17", SPLIT_TO_EVAL="train", PRINT_CONFIG=False)
    res, msg = trackeval.Evaluator(ev).evaluate(
        [trackeval.datasets.MotChallenge2DBox(ds)],
        [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR()])
    assert msg["MotChallenge2DBox"][""] == "Success", msg
    rows = []
    for q in seqs:
        r = res["MotChallenge2DBox"][""][q]
        h, c = r["pedestrian"]["HOTA"], r["pedestrian"]["CLEAR"]
        rows.append({"oracle": oracle, "phase": ph, "seq": q,
                     **{k: 100 * float(np.mean(h[k])) for k in
                        ("HOTA", "DetA", "DetRe", "DetPr", "LocA", "AssA")},
                     "MOTA": 100 * float(c["MOTA"]),
                     **{k: int(c[k]) for k in ("CLR_TP", "CLR_FN", "CLR_FP", "IDSW")},
                     "GT": int(c["CLR_TP"] + c["CLR_FN"])})
    return rows


def report(rows, seqs, phases, oracles):
    per = {}   # arm -> seq -> field -> mean over phases
    with open(DECOMP) as fh:
        dec = list(csv.DictReader(fh))
    for arm, ph in (("LK s8", None), ("D10 s12", set(phases))):
        for q in seqs:
            rs = [r for r in dec if r["arm"] == arm and r["seq"] == q
                  and (ph is None or int(r["phase"]) in ph)]
            per.setdefault(arm, {})[q] = {k: st.mean(float(r[k]) for r in rs) for k in FIELDS}
    for o in oracles:
        for q in seqs:
            rs = [r for r in rows if r["oracle"] == o and r["seq"] == q]
            per.setdefault(o, {})[q] = {k: st.mean(float(r[k]) for r in rs) for k in FIELDS}
    n = len(seqs)
    print(f"means over {n} dev sequences of per-sequence phase means (exploratory, dev; oracle "
          f"rows are bounds; LK s8: 8 phases; D10 s12 and oracles: phases "
          f"{','.join(map(str, phases))})")
    print("| arm | " + " | ".join(FIELDS) + " |")
    for a in per:
        print(f"| {a} | " + " | ".join(f"{st.mean(per[a][q][k] for q in seqs):.2f}"
                                       for k in FIELDS) + " |")
    for ref in ("LK s8", "D10 s12"):
        print(f"\npaired mean differences against {ref} (and sequences where the arm is lower)")
        for a in per:
            if a == ref or (ref == "D10 s12" and a == "LK s8"):
                continue
            parts = []
            for k in SHOW:
                d = [per[a][q][k] - per[ref][q][k] for q in seqs]
                parts.append(f"{k} {st.mean(d):+.2f} ({sum(x < 0 for x in d)}/{n} lower)")
            print(f"- {a}: " + "; ".join(parts))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--oracles", nargs="+", default=list(lib.ORACLES), choices=lib.ORACLES)
    ap.add_argument("--seqs", nargs="+", help="default: all 45 train sequences (sorted)")
    ap.add_argument("--phases", nargs="+", type=int, default=list(PHASES), choices=PHASES)
    ap.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    a = ap.parse_args(argv)
    seqs = a.seqs or sorted(p.name for p in DATA.iterdir())
    oracles = [o for o in lib.ORACLES if o in a.oracles]
    jobs = [(o, p, q, str(a.runs)) for o in oracles for p in a.phases for q in seqs]
    with get_context("spawn").Pool(a.workers) as pool:
        for _ in pool.imap_unordered(_job, jobs, chunksize=1):
            pass
        tasks = [(o, p, seqs, str(a.runs)) for o in oracles for p in a.phases]
        rows = [r for rs in pool.map(score, tasks, chunksize=1) for r in rs]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(a.out.name + ".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["oracle", "phase", "seq", *FIELDS])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(a.out)
    print(f"wrote {len(rows)} rows to {a.out}\n", flush=True)
    report(rows, seqs, a.phases, oracles)
    return 0


if __name__ == "__main__":
    sys.exit(main())
