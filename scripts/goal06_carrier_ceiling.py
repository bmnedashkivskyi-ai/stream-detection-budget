"""Goal 06 selection analysis (exploratory dev; dev GT used as an oracle, never gate data).

How much HOTA can any box carrier add at fixed stride 12? The LK tracker of sdb/track.py
is run unchanged (detector calls, IoU matching, births, removal), except that between
calls each box is moved by an ORACLE carrier that reads the dev GT (DanceTrack; SportsMOT
train for Goal 08 via ORACLE_DATA / ORACLE_DETS):
  for a box b at frame t-1, take the GT box g of frame t-1 with the largest IoU with b
  (IoU >= 0.3) whose id is also present at frame t; then
  mode "full":  b is mapped by the per-axis affine map taking g(t-1) to g(t)
                (translation and width/height change of the person's GT box);
  mode "trans": b moves by the centre motion of g, its size is kept;
  no such g:    b stays put.
Output: CSV in the run_schedules format (schedule = oracle_full_stride12 /
oracle_trans_stride12, 12 phases) evaluated with sdb.evaluate.

Usage: PYTHONPATH=. python scripts/goal06_carrier_ceiling.py RUNS OUT.csv SEQ...
"""
from __future__ import annotations

import csv
import multiprocessing as mp
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import os

# Goal 08 reuses this script on SportsMOT train: ORACLE_DATA / ORACLE_DETS (defaults: Goal 06).
DATA = Path(os.environ.get("ORACLE_DATA", "data/dancetrack/train1"))
DETS = Path(os.environ.get("ORACLE_DETS", "runs/dets/train1"))
MODES = ("full", "trans")


class _FrameIndex:
    """Stands in for a flow cache: item i carries the frame number t = i + 2."""

    def __init__(self, n):
        self.ndim, self.shape = 4, (n - 1, 2, 1, 1)

    def __getitem__(self, i):
        return np.full((2, 1, 1), i + 2, np.float32)


def _load_gt(seq):
    g = np.loadtxt(DATA / seq / "gt" / "gt.txt", delimiter=",")
    by = defaultdict(dict)
    for r in g:
        by[int(r[0])][int(r[1])] = np.array([r[2], r[3], r[2] + r[4], r[3] + r[5]], np.float64)
    return by


def _job(args):
    mode, phase, seq, runs = args
    import cv2
    cv2.setNumThreads(1)
    import sdb.track as T
    gt = _load_gt(seq)
    gt_arr = {t: (list(d), np.stack(list(d.values())).astype(np.float32)) for t, d in gt.items()}

    def oracle(ft, box, s, inner, scale_est, agg):
        t = int(ft[0, 0, 0])
        ids, boxes = gt_arr.get(t - 1, ([], np.zeros((0, 4), np.float32)))
        if not ids:
            return box.copy(), 1.0, np.zeros(0, np.float32)
        iou = T.iou_matrix(box[None].astype(np.float32), boxes)[0]
        for k in np.argsort(-iou):
            if iou[k] < 0.3:
                break
            g1 = gt[t].get(ids[k])
            if g1 is None:
                continue
            g0 = gt[t - 1][ids[k]]
            if mode == "trans":
                d = (g1[:2] + g1[2:]) / 2 - (g0[:2] + g0[2:]) / 2
                nb = box + np.array([d[0], d[1], d[0], d[1]])
            else:
                sx = (g1[2] - g1[0]) / max(g0[2] - g0[0], 1e-6)
                sy = (g1[3] - g1[1]) / max(g0[3] - g0[1], 1e-6)
                nb = np.array([g1[0] + (box[0] - g0[0]) * sx, g1[1] + (box[1] - g0[1]) * sy,
                               g1[0] + (box[2] - g0[0]) * sx, g1[1] + (box[3] - g0[1]) * sy])
            return nb.astype(np.float32), 1.0, np.zeros(0, np.float32)
        return box.copy(), 1.0, np.zeros(0, np.float32)

    T.flow_box_dense = oracle  # this process only
    files = sorted((DATA / seq / "img1").glob("*.jpg"))
    dets = dict(np.load(DETS / f"{seq}.npz"))
    cfg = {"flow_scale": 0.5, "inner": 0.8, "scale_est": True, "agg": "median"}
    rows, n_calls = T.run_sequence(files, dets, T.stride_schedule(12, phase), carrier="raft",
                                   flow=_FrameIndex(len(files)), carrier_cfg=cfg)
    T.write_mot(rows, Path(runs) / f"oracle_{mode}_stride12_p{phase}" / f"{seq}.txt")
    return mode, phase, seq, n_calls, len(files)


def main():
    runs, out, seqs = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    from sdb.evaluate import evaluate
    jobs = [(m, p, q, str(runs)) for m in MODES for p in range(12) for q in seqs]
    with mp.get_context("spawn").Pool(4) as pool:
        done = pool.map(_job, jobs, chunksize=1)
    info = {(m, p, q): (c, n) for m, p, q, c, n in done}
    fields = ["schedule", "phase", "seq", "calls", "frames", "HOTA", "DetA", "AssA",
              "MOTA", "IDF1", "IDSW", "config_sha256"]
    rows = []
    for m in MODES:
        for p in range(12):
            frames = {q: info[(m, p, q)][1] for q in seqs}
            res = evaluate(DATA, runs / f"oracle_{m}_stride12_p{p}", frames)
            for q in seqs:
                rows.append({"schedule": f"oracle_{m}_stride12", "phase": p, "seq": q,
                             "calls": info[(m, p, q)][0], "frames": frames[q],
                             **{k: repr(v) if isinstance(v, float) else v
                                for k, v in res[q].items()}, "config_sha256": ""})
            print(f"evaluated {m} p{p}", flush=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
