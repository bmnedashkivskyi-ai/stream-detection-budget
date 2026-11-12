"""Goal 07 direction 2, Task 2: lost-localization events of D10 on dev (exploratory, dev GT only).

Replays D10 (configs/d10_attempt01.json, stride12 at phases 0, 4, 8) on the 45 SportsMOT train
sequences with a logging snap_hook that changes nothing, writes the tracker files to
<runs>/stride12_p<phase>/<seq>.txt (byte-identical to runs/d10_dev/attempt01_A is the no-op
check), classifies every event (goal07_dir2_lib) and writes --out, one row per
(phase, seq, cls, fsc) with a count: cls is an event class, or "reported" (reported tracks) or
"own_present" (reported tracks whose own person is present) as H5 denominators; fsc = frames
since the last call, 1..11. Prints H0 (events per sequence against D10's FN and FP excess over
LK stride 8 from research/diagnostics/d10_error_decomp.csv), the H1-H4 shares and the H5 curve.

Run: .venv/bin/python research/diagnostics/goal07_dir2_events.py --runs runs/goal07_dir2/events_A \
         --out research/diagnostics/goal07_dir2_events_A.csv   (4 workers)
"""
from __future__ import annotations

import argparse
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
DENOMS = ("reported", "own_present")
FIELDS = ["phase", "seq", "cls", "fsc", "count"]


def _job(job):
    phase, seq, runs = job
    import cv2
    cv2.setNumThreads(1)
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    from sdb.track import iou_matrix, parse_light_config, run_sequence, stride_schedule, write_mot
    t0 = time.time()
    cfg, _ = parse_light_config(CFG)
    files = sorted((DATA / seq / "img1").glob("*.jpg"))
    dets = dict(np.load(DETS / f"{seq}.npz"))
    light = dict(np.load(LIGHT / f"{seq}.npz"))
    if int(dets["n_frames"]) != len(files):
        raise RuntimeError(f"{seq}: cached {dets['n_frames']} frames, found {len(files)}")
    gt = lib.load_gt(DATA / seq / "gt" / "gt.txt")
    log = []

    def hook(t, tids, reported, pre, light_all, light_scores, out, detail):
        log.append((t, list(tids), list(reported), pre, light_all, light_scores, out.copy(),
                    detail))
        return out

    rows, _ = run_sequence(files, dets, stride_schedule(K, phase), carrier="light",
                           light_dets=light, carrier_cfg=cfg, snap_hook=hook)
    write_mot(rows, Path(runs) / f"stride12_p{phase}" / f"{seq}.txt")
    calls = lib.call_frames(len(files), K, phase)
    own = lib.own_person(rows, gt, calls)
    last = {t: max(c for c in calls if c <= t) for t in range(1, len(files) + 1)}
    counts = {(c, f): 0 for c in (*lib.CLASSES, *DENOMS) for f in range(1, K)}
    n_ev = n_cls = 0
    for t, tids, rep, pre, la, ls, out, detail in log:
        fsc = t - last[t]
        ev = lib.classify(t, tids, rep, pre, la, ls, out, detail, gt.get(t), own)
        for _, c in ev:
            counts[(c, fsc)] += 1
        n_cls += len(ev)
        ids, gb = gt.get(t, (np.zeros(0, np.int64), np.zeros((0, 4), np.float32)))
        for i, tid in enumerate(tids):   # independent count of events and H5 denominators
            if not rep[i]:
                continue
            counts[("reported", fsc)] += 1
            g = own.get((tid, t))
            k = np.flatnonzero(ids == g) if g is not None else []
            if len(k):
                counts[("own_present", fsc)] += 1
                n_ev += iou_matrix(out[i:i + 1], gb[k[0]][None])[0, 0] < lib.EVENT_IOU
    assert n_cls == n_ev, f"{seq} p{phase}: classes sum to {n_cls}, events {n_ev}"
    callset = set(calls)
    n_rep = sum(1 for r in rows if r[0] not in callset)
    assert n_rep == sum(counts[("reported", f)] for f in range(1, K)), f"{seq} p{phase}: reported"
    print(f"p{phase} {seq}: {n_ev} events, {time.time() - t0:.0f}s", flush=True)
    return phase, seq, counts


def _read_decomp():
    by = {}
    with open(DECOMP) as fh:
        for r in csv.DictReader(fh):
            by.setdefault((r["arm"], r["seq"]), []).append((int(r["phase"]), r))
    return by


def report(results, seqs, phases):
    """Print H0, H1-H4 shares and the H5 curve from {(phase, seq): counts}."""
    ev = {q: st.mean(sum(results[(p, q)][(c, f)] for c in lib.CLASSES for f in range(1, K))
                     for p in phases) for q in seqs}
    dec = _read_decomp()

    def mean_of(arm, q, field, ph=None):
        rs = [r for p, r in dec[(arm, q)] if ph is None or p in ph]
        return st.mean(float(r[field]) for r in rs)

    print("H0: events per sequence (mean over phases) vs FN and FP excess of D10 s12 "
          "(phases " + ",".join(map(str, phases)) + ") over LK s8 (8 phases); exploratory, dev")
    print("| seq | events | dFN | dFP |")
    tot = {"ev": 0.0, "dfn": 0.0, "dfp": 0.0}
    for q in seqs:
        dfn = mean_of("D10 s12", q, "CLR_FN", phases) - mean_of("LK s8", q, "CLR_FN")
        dfp = mean_of("D10 s12", q, "CLR_FP", phases) - mean_of("LK s8", q, "CLR_FP")
        print(f"| {q} | {ev[q]:.1f} | {dfn:.1f} | {dfp:.1f} |")
        tot["ev"] += ev[q]
        tot["dfn"] += dfn
        tot["dfp"] += dfp
    print(f"sum over {len(seqs)} sequences: events {tot['ev']:.1f}, dFN {tot['dfn']:.1f}, "
          f"dFP {tot['dfp']:.1f}; events / dFN = "
          f"{tot['ev'] / tot['dfn'] if tot['dfn'] else float('nan'):.3f}, events / dFP = "
          f"{tot['ev'] / tot['dfp'] if tot['dfp'] else float('nan'):.3f}")
    tc = {c: sum(r[(c, f)] for r in results.values() for f in range(1, K)) for c in lib.CLASSES}
    n = sum(tc.values())
    print(f"\nH1-H4: shares of {n} events (all phases and sequences)")
    for c in lib.CLASSES:
        print(f"- {c}: {tc[c]} ({100 * tc[c] / n if n else float('nan'):.1f}%)")
    print("\nH5: events / reported tracks and events / reported tracks with own person present, "
          "by frames since call")
    print("| fsc | events | reported | own_present | ev/reported | ev/own_present |")
    for f in range(1, K):
        e = sum(r[(c, f)] for r in results.values() for c in lib.CLASSES)
        rp = sum(r[("reported", f)] for r in results.values())
        op = sum(r[("own_present", f)] for r in results.values())
        print(f"| {f} | {e} | {rp} | {op} | {e / rp if rp else float('nan'):.4f} | "
              f"{e / op if op else float('nan'):.4f} |")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seqs", nargs="+", help="default: all 45 train sequences (sorted)")
    ap.add_argument("--phases", nargs="+", type=int, default=list(PHASES), choices=PHASES)
    ap.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    a = ap.parse_args(argv)
    seqs = a.seqs or sorted(p.name for p in DATA.iterdir())
    jobs = [(p, q, str(a.runs)) for p in a.phases for q in seqs]
    with get_context("spawn").Pool(a.workers) as pool:
        res = {(p, q): c for p, q, c in pool.imap_unordered(_job, jobs, chunksize=1)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(a.out.name + ".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for p in a.phases:
            for q in seqs:
                for c in (*lib.CLASSES, *DENOMS):
                    for f in range(1, K):
                        w.writerow({"phase": p, "seq": q, "cls": c, "fsc": f,
                                    "count": res[(p, q)][(c, f)]})
    tmp.replace(a.out)
    print(f"wrote {a.out}\n", flush=True)
    report(res, seqs, a.phases)
    return 0


if __name__ == "__main__":
    sys.exit(main())
