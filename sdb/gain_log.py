"""Frame-matched call-gain rows for the D7 policy.

One job per (training sequence, phase p in 0..15): run stride_schedule(16, p) with AppSignal,
call policy.features on every consulted frame t >= 2 and record, per frame, the pre-call
view error e_t = box_error(GT at t, reported boxes the schedule saw at t), whether p called
at t, gap = frames_since_call + 1, and the 13 features. The parent groups the 16 phases of
a sequence and labels (see build_rows): a row for (p, t) exists when p does not call t,
gap in [9, 11], t + 4 <= n and p makes no call in t+1..t+4;
y = mean(e^p_{t+1..t+4}) - mean(e^{p*}_{t+1..t+4}) with p* = (t - 1) % 16 the phase that
calls at t. Output npz: X, y, seq, stride (=16), gap, is_call (=0), phase; plus
--out + ".meta.json".
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

from sdb.policy import FeatureState, box_error, features, load_gt
from sdb.track import run_sequence, stride_schedule

K = 16
MIN_GAP, MAX_GAP, HORIZON = 9, 11, 4


def log_phase(seq_dir: Path, dets, phase: int, signal=None):
    """Run phase `phase` of stride 16. Returns e, call, gap, X for frames t = 2..n
    (index t - 2): pre-call-view error, called-at-t, frames_since_call + 1, features."""
    files = sorted((Path(seq_dir) / "img1").glob("*.jpg"))
    gt = load_gt(seq_dir)
    base = stride_schedule(K, phase)
    fstate = FeatureState()
    X, e, gap, call = [], [], [], []

    def sched(st):
        X.append(features(st, fstate))
        e.append(box_error(gt.get(st.frame, np.zeros((0, 4), np.float32)), st.track_boxes))
        gap.append(st.frames_since_call + 1)
        c = bool(base(st))
        call.append(int(c))
        return c

    run_sequence(files, dets, sched, signal=signal)
    return (np.array(e, np.float64), np.array(call, np.int64), np.array(gap, np.int64),
            np.array(X, np.float64).reshape(-1, 13))


def build_rows(series: dict, n: int, return_frame: bool = False):
    """series: {phase: (e, call, gap, X)} each indexed t - 2 (t = 2..n). Returns
    X, y, gap, phase (and the frame t when return_frame)."""
    Xs, ys, gs, ps, fr = [], [], [], [], []
    for p in sorted(series):
        e, call, gap, X = series[p]
        for t in range(2, n - HORIZON + 1):          # t + 4 <= n
            i = t - 2
            if call[i] or not (MIN_GAP <= gap[i] <= MAX_GAP):
                continue
            if call[i + 1:i + 1 + HORIZON].any():     # frames t+1..t+4
                continue
            q = (t - 1) % K                           # phase that calls at t
            sl = slice(i + 1, i + 1 + HORIZON)
            ys.append(float(e[sl].mean() - series[q][0][sl].mean()))
            Xs.append(X[i]); gs.append(int(gap[i])); ps.append(p); fr.append(t)
    out = (np.array(Xs, np.float64).reshape(-1, 13), np.array(ys, np.float64),
           np.array(gs, np.int64), np.array(ps, np.int64))
    return out + (np.array(fr, np.int64),) if return_frame else out


def _job(job):
    seq, phase, data, dets_dir, use_signal, device = job
    import cv2
    cv2.setNumThreads(1)
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    t0 = time.time()
    signal = None
    if use_signal:
        from sdb.appearance import AppSignal, Embedder
        if device not in _EMB:
            _EMB[device] = Embedder(device=device)
        signal = AppSignal(_EMB[device])
    dets = dict(np.load(Path(dets_dir) / f"{seq}.npz"))
    res = log_phase(Path(data) / seq, dets, phase, signal)
    print(f"{seq} phase{phase}: {len(res[0])} frames, {time.time() - t0:.0f}s", flush=True)
    return seq, phase, res


_EMB: dict = {}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--dets", type=Path, required=True)
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--embed-device", default="cuda")
    ap.add_argument("--allow-any-seq", action="store_true",
                    help="tests only: skip the training-sequence guard")
    ap.add_argument("--inline", action="store_true", help="tests only: run jobs in this process")
    ap.add_argument("--no-signal", action="store_true",
                    help="tests only: use point-survival confidences instead of AppSignal")
    a = ap.parse_args(argv)
    if not a.allow_any_seq:
        from sdb.policy_train import TRAIN_SEQS
        bad = sorted(set(a.seqs) - TRAIN_SEQS)
        if bad:
            raise ValueError(f"not training sequences (dev/val are never read by training): {bad}")
    if a.workers < 1:
        ap.error("--workers must be >= 1")
    if a.workers > 4:
        ap.error("--workers > 4 is not allowed on this host")
    from sdb.run_schedules import build_meta
    raw_argv = list(sys.argv if argv is None else ["gain_log", *argv])
    jobs = [(q, p, str(a.data), str(a.dets), not a.no_signal, a.embed_device)
            for q in a.seqs for p in range(K)]
    if a.inline:
        done = [_job(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(a.workers) as pool:
            done = pool.map(_job, jobs, chunksize=1)
    parts = {k: [] for k in ("X", "y", "seq", "gap", "phase")}
    for q in a.seqs:
        series = {p: r for s, p, r in done if s == q}
        assert sorted(series) == list(range(K)), (q, sorted(series))
        assert len({len(r[0]) for r in series.values()}) == 1, (q, "unequal phase lengths")
        n = len(series[0][0]) + 1
        X, y, gap, phase = build_rows(series, n)
        parts["X"].append(X); parts["y"].append(y); parts["gap"].append(gap)
        parts["phase"].append(phase); parts["seq"].append(np.array([q] * len(y)))
    X = np.concatenate(parts["X"])
    y = np.concatenate(parts["y"])
    out = {"X": X, "y": y, "seq": np.concatenate(parts["seq"]).astype(str),
           "stride": np.full(len(y), K, np.int64), "gap": np.concatenate(parts["gap"]),
           "is_call": np.zeros(len(y), np.int64), "phase": np.concatenate(parts["phase"])}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(a.out.name + ".tmp.npz")
    np.savez(tmp, **out)
    tmp.replace(a.out)   # atomic: a partial file never carries the final name
    meta = build_meta(raw_argv, a.dets, a.seqs, "")
    meta.update(n_rows=int(len(y)), nan_count=int(np.isnan(X).sum() + np.isnan(y).sum()))
    a.out.with_name(a.out.name + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {len(y)} rows to {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
