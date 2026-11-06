"""Training-row logger for the learned call policy (D6).

For each (sequence, stride) job: run phase-0 strideK with AppSignal, call
policy.features on every consulted frame, and log a row for each
frame (call frames included: the pre-call view) with frames_since_call + 1 in [min_gap, max_gap]. The label is
box_error(GT at t, reported boxes the schedule saw at t, before any call at t).

Output: --out npz with X (n,13), y, seq, stride, gap, is_call; --out + ".meta.json"
(argv, git commit, dets sha256).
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


def log_sequence(seq_dir: Path, dets, stride: int, min_gap: int, max_gap: int, signal=None,
                 schedule=None):
    """Returns X (n,13), y (n,), gap (n,), is_call (n,) for one sequence at phase-0 stride,
    or under `schedule` when given (D6 attempt 07: on-policy rows; stride is then ignored)."""
    files = sorted((Path(seq_dir) / "img1").glob("*.jpg"))
    gt = load_gt(seq_dir)
    base = schedule if schedule is not None else stride_schedule(stride, 0)
    fstate = FeatureState()
    X, y, gap, is_call = [], [], [], []

    def sched(st):
        x = features(st, fstate)
        call = base(st)
        g = st.frames_since_call + 1
        if min_gap <= g <= max_gap:
            X.append(x)
            y.append(box_error(gt.get(st.frame, np.zeros((0, 4), np.float32)), st.track_boxes))
            gap.append(g)
            is_call.append(int(bool(call)))
        return call

    run_sequence(files, dets, sched, signal=signal)
    return (np.array(X, np.float64).reshape(-1, 13), np.array(y, np.float64),
            np.array(gap, np.int64), np.array(is_call, np.int64))


_EMB: dict = {}


def _policy_schedule(path):
    """A fresh PolicyTrigger from a windowed_policy config (model sha checked)."""
    from sdb.policy import PolicyTrigger
    from sdb.trigger import parse_trigger_config, split_trigger_params
    params, _ = parse_trigger_config(Path(path))
    return PolicyTrigger.from_params(split_trigger_params(params)[0])


def _job(job):
    seq, stride, data, dets_dir, min_gap, max_gap, use_signal, device, policy_cfg = job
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
    sched = _policy_schedule(policy_cfg) if policy_cfg else None
    X, y, gap, ic = log_sequence(Path(data) / seq, dets, stride, min_gap, max_gap, signal, sched)
    print(f"{seq} stride{stride}: {len(y)} rows, {time.time() - t0:.0f}s", flush=True)
    return seq, stride, X, y, gap, ic


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--dets", type=Path, required=True)
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--strides", nargs="+", type=int, default=[12, 16, 24])
    ap.add_argument("--min-gap", type=int, default=9)
    ap.add_argument("--max-gap", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--embed-device", default="cuda")
    ap.add_argument("--allow-any-seq", action="store_true",
                    help="tests only: skip the training-sequence guard")
    ap.add_argument("--policy-config", type=Path, default=None,
                    help="log under this windowed_policy config instead of --strides (stride column 0)")
    ap.add_argument("--inline", action="store_true", help="tests only: run jobs in this process")
    ap.add_argument("--no-signal", action="store_true",
                    help="tests only: use point-survival confidences instead of AppSignal")
    a = ap.parse_args(argv)
    if not a.allow_any_seq:
        from sdb.policy_train import TRAIN_SEQS
        bad = sorted(set(a.seqs) - TRAIN_SEQS)
        if bad:
            raise ValueError(f"not training sequences (dev/val are never read by training): {bad}")
    if a.workers > 4:
        ap.error("--workers > 4 is not allowed on this host")
    from sdb.run_schedules import build_meta
    raw_argv = list(sys.argv if argv is None else ["policy_log", *argv])
    pcfg = str(a.policy_config) if a.policy_config else None
    strides = [0] if pcfg else a.strides
    jobs = [(q, k, str(a.data), str(a.dets), a.min_gap, a.max_gap, not a.no_signal,
             a.embed_device, pcfg) for q in a.seqs for k in strides]
    if a.inline:
        done = [_job(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(a.workers) as pool:
            done = pool.map(_job, jobs, chunksize=1)
    X = np.concatenate([d[2] for d in done])
    out = {"X": X, "y": np.concatenate([d[3] for d in done]),
           "seq": np.concatenate([[d[0]] * len(d[3]) for d in done]).astype(str),
           "stride": np.concatenate([[d[1]] * len(d[3]) for d in done]).astype(np.int64),
           "gap": np.concatenate([d[4] for d in done]),
           "is_call": np.concatenate([d[5] for d in done])}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **out)
    meta = build_meta(raw_argv, a.dets, a.seqs, "")
    meta.update(n_rows=int(len(X)), nan_count=int(np.isnan(X).sum() + np.isnan(out["y"]).sum()))
    a.out.with_name(a.out.name + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {len(X)} rows to {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
