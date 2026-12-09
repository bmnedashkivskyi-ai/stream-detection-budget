"""D22: ground-truth oracle for when to call the detector, for the LK carrier.

Between detector calls `run_sequence` (carrier "lk") reports exactly the detections
(score >= DET_SCORE) of the last call frame a, each moved by `flow_box` from a to t one frame
at a time. So a table T[a - 1, d] = box_error(GT_{a+d}, boxes of a moved to a+d) gives the
per-frame box error of every schedule: frame t costs T[a(t) - 1, t - a(t)].

dp_schedule picks the calls 1 = c_1 < ... < c_m (m <= n_max, every gap and the tail to n + 1
<= gmax) that minimise the summed error; ties go to fewer calls, then to the earliest
previous call at each backtracking step.

CLI: per sequence writes <out-dir>/<seq>.table.npy; then <out-dir>/schedules.json
({k: {seq: [frames]}}) and <out-dir>/summary.csv (seq,k,n,n_max,calls,oracle_err,
stride_p0_err). Before anything is written, per sequence and budget k (gap cap 4k): check 1
the table reproduces the real tracker's per-frame box error (stride k phase 0 and the oracle
schedule, 1e-6), check 2 oracle error <= stride k phase 0 error, check 3 cap, frame 1, gaps.
Any failure: exit 1, nothing written. An --out-dir that exists and is not empty: exit 2.
Last, after all checks, <out-dir>/meta.json (sorted keys): git HEAD, argv without --out-dir,
gmax, budgets, seqs, sha256 of each dets <seq>.npz and each <data>/<seq>/gt/gt.txt; nothing in it differs between two
identical passes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

import numpy as np

from sdb.policy import box_error, load_gt
from sdb.track import DET_SCORE, flow_box, load_gray, run_sequence, stride_schedule

GAP_FACTOR = 4   # G_k = 4k
CHECK1_TOL = 1e-6
CHECK2_TOL = 1e-9

_EMPTY = np.zeros((0, 4), np.float32)


def call_cap(n: int, k: int) -> int:
    """N_k: the call count of stride k phase 0 on n frames."""
    return 1 + (n - 1) // k


def carry_table(frame_files: list[Path], dets: dict, gt: dict[int, np.ndarray],
                G: int = 64) -> np.ndarray:
    """(n, G) float64; T[a-1, d] = box_error of frame a's detections (score >= DET_SCORE)
    carried by flow_box to frame a + d, against GT of a + d; NaN where a + d > n."""
    n = len(frame_files)
    gray = [load_gray(p) for p in frame_files]
    keep = dets["scores"] >= DET_SCORE
    by_frame = {int(f): dets["boxes"][keep & (dets["frame"] == f)]
                for f in np.unique(dets["frame"][keep])}
    T = np.full((n, G), np.nan)
    for a in range(1, n + 1):
        boxes = [b.copy() for b in by_frame.get(a, _EMPTY)]
        for d in range(min(G, n - a + 1)):
            t = a + d
            if d > 0:
                boxes = [flow_box(gray[t - 2], gray[t - 1], b)[0] for b in boxes]
            rep = np.array(boxes, np.float32).reshape(-1, 4)
            T[a - 1, d] = box_error(gt.get(t, _EMPTY), rep)
    return T


def total_error(T: np.ndarray, calls: list[int]) -> float:
    """Summed per-frame error of the schedule `calls` (1-based, sorted, starting at 1)."""
    n = T.shape[0]
    ends = list(calls[1:]) + [n + 1]
    return float(sum(T[a - 1, d] for a, c in zip(calls, ends) for d in range(c - a)))


def dp_schedule(T: np.ndarray, n_max: int, gmax: int) -> list[int]:
    """Calls minimising total_error with <= n_max calls, frame 1 first, gaps (tail to n + 1
    included) <= gmax. Ties: fewest calls, then the first argmin (earliest previous call) at
    each backtracking step. ValueError if infeasible or gmax > T.shape[1]."""
    n, G = T.shape
    if gmax > G:
        raise ValueError(f"gmax {gmax} > table width {G}")
    if n_max < 1 or n_max * gmax < n:
        raise ValueError(f"infeasible: n_max {n_max} x gmax {gmax} < n {n}")
    # S[a, g] = sum_{d < g} T[a-1, d], a = 1..n (row 0 unused), g = 0..gmax; only g <= n+1-a used
    S = np.zeros((n + 1, gmax + 1))
    S[1:, 1:] = np.cumsum(np.nan_to_num(T[:, :gmax], nan=0.0), axis=1)
    inf = np.inf
    V = np.full((n_max + 1, n + 2), inf)       # V[j, c]: frames 1..c-1, j calls, next at c
    arg = np.zeros((n_max + 1, n + 2), np.int64)
    for c in range(2, min(gmax, n) + 2):
        V[1, c] = S[1, c - 1]
    cs = np.arange(n + 2)
    for j in range(2, n_max + 1):
        # candidates ordered by a ascending (g descending), so argmin is the earliest a
        cand = np.full((gmax, n + 2), inf)
        for i, g in enumerate(range(gmax, 0, -1)):
            a = cs - g
            ok = (a >= 1) & (cs >= 2)
            cand[i, ok] = V[j - 1, a[ok]] + S[a[ok], g]
        best = np.argmin(cand, axis=0)
        V[j] = cand[best, cs]
        arg[j] = cs - (gmax - best)
    jstar = 1 + int(np.argmin(V[1:, n + 1]))
    if not np.isfinite(V[jstar, n + 1]):
        raise ValueError("infeasible")
    calls, c = [], n + 1
    for j in range(jstar, 1, -1):
        c = int(arg[j, c])
        calls.append(c)
    return [1] + calls[::-1]


def check_schedule(calls: list[int], n: int, n_max: int, gmax: int) -> list[str]:
    """Check 3: problems with a call list (empty = valid)."""
    bad = []
    if not calls or calls[0] != 1:
        bad.append("frame 1 not called")
    if len(calls) > n_max:
        bad.append(f"{len(calls)} calls > cap {n_max}")
    if list(calls) != sorted(set(calls)) or (calls and calls[-1] > n):
        bad.append("calls not strictly increasing within 1..n")
    gaps = [b - a for a, b in zip(calls, list(calls[1:]) + [n + 1])]
    if gaps and max(gaps) > gmax:
        bad.append(f"gap {max(gaps)} > {gmax}")
    return bad


def errors_from_rows(rows, gt: dict, n: int) -> np.ndarray:
    """Per-frame box_error (n,) of run_sequence rows (frame, id, x, y, w, h, conf)."""
    by: dict[int, list] = {}
    for f, _i, x, y, w, h, _c in rows:
        by.setdefault(int(f), []).append((x, y, x + w, y + h))
    return np.array([box_error(gt.get(t, _EMPTY), np.array(by.get(t, []), np.float32))
                     for t in range(1, n + 1)])


def per_frame_lookup(T: np.ndarray, calls: list[int]) -> np.ndarray:
    """(n,) T[a(t)-1, t-a(t)] for the schedule `calls`."""
    n = T.shape[0]
    out = np.empty(n)
    ends = list(calls[1:]) + [n + 1]
    for a, c in zip(calls, ends):
        out[a - 1:c - 1] = T[a - 1, :c - a]
    return out


def calls_schedule(calls):
    """A run_sequence schedule calling exactly on the given frames (frame 1 is always called)."""
    s = frozenset(int(c) for c in calls)
    return lambda st: st.frame in s


def _seq_job(job):
    seq, data, dets_dir, gmax, budgets = job
    import cv2
    cv2.setNumThreads(1)
    files = sorted((Path(data) / seq / "img1").glob("*.jpg"))
    dets = dict(np.load(Path(dets_dir) / f"{seq}.npz"))
    n = len(files)
    if int(dets["n_frames"]) != n:
        raise RuntimeError(f"{seq}: cached {dets['n_frames']} frames, found {n}")
    gt = load_gt(Path(data) / seq)
    T = carry_table(files, dets, gt, G=gmax)
    fails, sched, summ = [], {}, []
    for k in budgets:
        n_max, gk = call_cap(n, k), GAP_FACTOR * k
        calls = dp_schedule(T, n_max, gk)
        stride = list(range(1, n + 1, k))
        sched[k] = calls
        fails += [f"{seq} k={k} check 3: {m}" for m in check_schedule(calls, n, n_max, gk)]
        for name, sch, cl in (("stride p0", stride_schedule(k, 0), stride),
                              ("oracle", calls_schedule(calls), calls)):
            rows, n_calls = run_sequence(files, dets, sch)
            if n_calls != len(cl):
                fails.append(f"{seq} k={k} check 1 {name}: tracker made {n_calls} calls, "
                             f"schedule has {len(cl)}")
            diff = np.abs(errors_from_rows(rows, gt, n) - per_frame_lookup(T, cl))
            if not diff.max() <= CHECK1_TOL:
                fails.append(f"{seq} k={k} check 1 {name}: max |tracker - table| "
                             f"{diff.max():.3g} at frame {int(np.argmax(diff)) + 1}")
        oe, se = total_error(T, calls), total_error(T, stride)
        if not oe <= se + CHECK2_TOL:
            fails.append(f"{seq} k={k} check 2: oracle {oe!r} > stride p0 {se!r}")
        summ.append({"seq": seq, "k": k, "n": n, "n_max": n_max, "calls": len(calls),
                     "oracle_err": repr(oe), "stride_p0_err": repr(se)})
    print(f"{seq}: n={n} done", flush=True)
    return seq, T, sched, summ, fails


def _argv_without_out_dir(argv: list[str]) -> list[str]:
    out, skip = [], False
    for x in argv:
        if skip:
            skip = False
        elif x == "--out-dir":
            skip = True
        elif not x.startswith("--out-dir="):
            out.append(x)
    return out


def _git_head() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--dets", type=Path, required=True)
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--gmax", type=int, default=64, help="table width G")
    ap.add_argument("--budgets", type=int, nargs="+", default=[8, 12, 16])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    if len(set(a.seqs)) != len(a.seqs):
        ap.error("duplicate names in --seqs")
    if len(set(a.budgets)) != len(a.budgets) or min(a.budgets) < 1:
        ap.error("--budgets must be distinct positive integers")
    if GAP_FACTOR * max(a.budgets) > a.gmax:
        ap.error(f"--gmax {a.gmax} < {GAP_FACTOR} x largest budget {max(a.budgets)}")
    if a.out_dir.exists() and (not a.out_dir.is_dir() or any(a.out_dir.iterdir())):
        ap.error(f"--out-dir {a.out_dir} exists and is not an empty directory")
    budgets = sorted(a.budgets)
    jobs = [(q, str(a.data), str(a.dets), a.gmax, budgets) for q in sorted(a.seqs)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers) as pool:
        res = {r[0]: r for r in pool.imap_unordered(_seq_job, jobs, chunksize=1)}
    fails = [f for q in sorted(res) for f in res[q][4]]
    if fails:
        for f in fails:
            print(f"ORACLE CHECK FAILED {f}", file=sys.stderr)
        return 1
    seqs = sorted(res)
    sched = {str(k): {q: res[q][2][k] for q in seqs} for k in budgets}
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=["seq", "k", "n", "n_max", "calls", "oracle_err",
                                        "stride_p0_err"], lineterminator="\n")
    w.writeheader()
    w.writerows(r for q in seqs for r in res[q][3])
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for q in seqs:
        np.save(a.out_dir / f"{q}.table.npy", res[q][1])
    (a.out_dir / "schedules.json").write_text(json.dumps(sched, sort_keys=True))
    (a.out_dir / "summary.csv").write_text(buf.getvalue())
    meta = {"git_commit": _git_head(), "argv": _argv_without_out_dir(argv), "gmax": a.gmax,
            "budgets": budgets, "seqs": seqs,
            "dets_sha256": {q: hashlib.sha256((a.dets / f"{q}.npz").read_bytes()).hexdigest()
                            for q in seqs},
            "gt_sha256": {q: hashlib.sha256((Path(a.data) / q / "gt" / "gt.txt").read_bytes()).hexdigest()
                          for q in seqs}}
    (a.out_dir / "meta.json").write_text(json.dumps(meta, sort_keys=True))
    print(f"wrote {len(seqs)} tables, schedules.json, summary.csv, meta.json to {a.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
