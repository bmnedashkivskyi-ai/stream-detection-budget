"""D8 diagnosis, part 2 (exploratory dev; dev GT for diagnosis only).

(1) Projection gain: GT boxes carried K = 12 frames (starts every 24 frames, as
scripts/d8_carrier_diag.py) by LK and by the RAFT dense step of CONFIG; on boxes whose GT
centre moved >= 0.15 of the box side (sqrt of area) in 12 frames, gain = (carried centre
motion . GT centre motion) / |GT centre motion|^2 (1 = follows GT).
(2) Frozen size: mean |log(area_gt(t0 + k) / area_gt(t0))| over the same GT boxes, i.e.
the size error of a box that keeps its size.

Usage: PYTHONPATH=. python scripts/d8_carrier_gain.py CONFIG FLOWDIR SEQ...
"""
import importlib.util
import json
import sys
from multiprocessing import Pool

import numpy as np

from sdb.track import flow_box, flow_box_dense, load_gray_sized

_spec = importlib.util.spec_from_file_location("d8diag", "scripts/d8_carrier_diag.py")
d = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d)


def centre(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def one(args):
    seq, cfg, fd = args
    gt = d.load_gt(seq)
    files = sorted((d.DATA / seq / "img1").glob("*.jpg"))
    flow = np.load(f"{fd}/{seq}.npy", mmap_mode="r")
    gain, frozen = [], {k: [] for k in (1, 4, 8, 12)}
    for t0 in range(1, len(files) - d.K + 1, d.STEP):
        ids = list(gt.get(t0, {}))
        if not ids:
            continue
        b0 = np.stack([gt[t0][i] for i in ids])
        for n, i in enumerate(ids):
            for k in frozen:
                g = gt.get(t0 + k, {}).get(i)
                if g is not None:
                    frozen[k].append(abs(np.log((g[2] - g[0]) * (g[3] - g[1])
                                                / ((b0[n, 2] - b0[n, 0]) * (b0[n, 3] - b0[n, 1])))))
        lk, rf = b0.copy(), b0.copy()
        prev, _ = load_gray_sized(files[t0 - 1])
        for k in range(1, d.K + 1):
            t = t0 + k
            cur, _ = load_gray_sized(files[t - 1])
            ft = np.asarray(flow[t - 2], np.float32)
            for n in range(len(ids)):
                lk[n] = flow_box(prev, cur, lk[n])[0]
                rf[n] = flow_box_dense(ft, rf[n], cfg["flow_scale"], cfg["inner"],
                                       cfg["scale_est"], cfg["agg"])[0]
            prev = cur
        for n, i in enumerate(ids):
            g = gt.get(t0 + d.K, {}).get(i)
            if g is None:
                continue
            m = centre(g) - centre(b0[n])
            side = np.sqrt((b0[n, 2] - b0[n, 0]) * (b0[n, 3] - b0[n, 1]))
            if np.linalg.norm(m) < 0.15 * side:
                continue
            gain.append(((centre(lk[n]) - centre(b0[n])) @ m / (m @ m),
                         (centre(rf[n]) - centre(b0[n])) @ m / (m @ m)))
    return gain, frozen


def main():
    cfg = json.load(open(sys.argv[1]))
    fd, seqs = sys.argv[2], sys.argv[3:]
    with Pool(4) as p:
        outs = p.map(one, [(s, cfg, fd) for s in seqs])
    r = np.array([x for o in outs for x in o[0]])
    print(f"config {sys.argv[1]}; {len(seqs)} sequences; K {d.K}; starts every {d.STEP} frames")
    print(f"(1) boxes whose GT centre moved >= 0.15 side in {d.K} frames: n={len(r)}")
    print(f"    projection gain: LK median {np.median(r[:, 0]):.3f} mean {r[:, 0].mean():.3f}; "
          f"RAFT median {np.median(r[:, 1]):.3f} mean {r[:, 1].mean():.3f}")
    for k in (1, 4, 8, 12):
        v = [x for o in outs for x in o[1][k]]
        print(f"(2) k={k:2d} n={len(v)} frozen-size mean |log area ratio| {np.mean(v):.3f}")


if __name__ == "__main__":
    main()
