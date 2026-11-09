"""D8 diagnosis: carrier-only box drift, LK vs the RAFT dense step of a carrier config.

From GT boxes at a start frame t0 (every STEP frames), each GT box is carried K frames by
(a) the LK step `flow_box` and (b) `flow_box_dense` with the config's settings on the cached
flow; IoU with the same GT id at t0 + k is recorded (k = 1..K, id present at both frames).
No detector, no association. Boxes split by crowding at t0: max IoU with another GT box
>= 0.1 ("overlap") or < 0.1 ("clear").

Usage: PYTHONPATH=. python scripts/d8_carrier_diag.py CONFIG FLOWDIR SEQ... (prints a table; exploratory dev).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from sdb.track import flow_box, flow_box_dense, iou_matrix, load_gray_sized

K, STEP = 12, 24
DATA = Path("data/dancetrack/train1")


def load_gt(seq):
    g = np.loadtxt(DATA / seq / "gt" / "gt.txt", delimiter=",")
    by = defaultdict(dict)
    for r in g:
        by[int(r[0])][int(r[1])] = np.array([r[2], r[3], r[2] + r[4], r[3] + r[5]], np.float32)
    return by


def one(args):
    seq, cfg, flowdir = args
    gt = load_gt(seq)
    files = sorted((DATA / seq / "img1").glob("*.jpg"))
    flow = np.load(Path(flowdir) / f"{seq}.npy", mmap_mode="r")
    out = defaultdict(list)  # (carrier, crowd, k) -> ious
    for t0 in range(1, len(files) - K + 1, STEP):
        ids = list(gt.get(t0, {}))
        if not ids:
            continue
        b0 = np.stack([gt[t0][i] for i in ids])
        io = iou_matrix(b0, b0)
        np.fill_diagonal(io, 0)
        crowd = ["overlap" if m >= 0.1 else "clear" for m in io.max(1)]
        lk = b0.copy()
        rf = b0.copy()
        prev, _ = load_gray_sized(files[t0 - 1])
        for k in range(1, K + 1):
            t = t0 + k
            cur, _ = load_gray_sized(files[t - 1])
            ft = np.asarray(flow[t - 2], np.float32)
            for n in range(len(ids)):
                lk[n] = flow_box(prev, cur, lk[n])[0]
                rf[n] = flow_box_dense(ft, rf[n], cfg["flow_scale"], cfg["inner"],
                                       cfg["scale_est"], cfg["agg"])[0]
            prev = cur
            for n, i in enumerate(ids):
                g = gt.get(t, {}).get(i)
                if g is None:
                    continue
                for name, b in (("lk", lk), ("raft", rf)):
                    out[(name, crowd[n], k)].append(float(iou_matrix(b[n:n + 1], g[None])[0, 0]))
                    gw, gh = g[2] - g[0], g[3] - g[1]
                    bw, bh = b[n, 2] - b[n, 0], b[n, 3] - b[n, 1]
                    c = np.hypot((b[n, 0] + b[n, 2] - g[0] - g[2]) / 2,
                                 (b[n, 1] + b[n, 3] - g[1] - g[3]) / 2) / np.sqrt(gw * gh)
                    out[("c_" + name, crowd[n], k)].append(float(c))
                    out[("s_" + name, crowd[n], k)].append(float(np.log(bw * bh / (gw * gh))))
    return out


def main():
    cfg = json.load(open(sys.argv[1]))
    flowdir, seqs = sys.argv[2], sys.argv[3:]
    tot = defaultdict(list)
    with Pool(4) as p:
        for o in p.map(one, [(s, cfg, flowdir) for s in seqs]):
            for key, v in o.items():
                tot[key].extend(v)
    print(f"config {sys.argv[1]}; {len(seqs)} sequences; starts every {STEP} frames; mean IoU with GT")
    for crowd in ("clear", "overlap", "all"):
        print(f"\n[{crowd}]  k   n      LK    RAFT  RAFT-LK  LK<0.5  RAFT<0.5")
        for k in (1, 2, 4, 6, 8, 10, 12):
            def get(c):
                return (tot[(c, crowd, k)] if crowd != "all"
                        else tot[(c, "clear", k)] + tot[(c, "overlap", k)])
            a, b = np.array(get("lk")), np.array(get("raft"))
            print(f"  {k:2d} {len(a):6d}  {a.mean():.3f}  {b.mean():.3f}  {b.mean() - a.mean():+.3f}"
                  f"  {(a < 0.5).mean():.3f}   {(b < 0.5).mean():.3f}"
                  f"   centre/side LK {np.mean(get('c_lk')):.3f} RAFT {np.mean(get('c_raft')):.3f}"
                  f"   log-area mean LK {np.mean(get('s_lk')):+.3f} RAFT {np.mean(get('s_raft')):+.3f}"
                  f"  |.| LK {np.mean(np.abs(get('s_lk'))):.3f} RAFT {np.mean(np.abs(get('s_raft'))):.3f}")


if __name__ == "__main__":
    main()
