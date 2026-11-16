"""D12 grounding (exploratory dev, SportsMOT train; dev GT read for diagnosis only; the existing
LK step, no D12 code): is LK's under-following of a person's centre motion stable per person?

From GT boxes at start frames t0 = 1, 13, 25, ... (consecutive 12-frame intervals, as stride 12),
each GT box is carried K = 12 frames by `flow_box` (no detector, no association). On intervals
where the GT centre moved >= MIN_MOVE of the box side (sqrt of area), the projection gain is
gain = (LK centre motion . GT centre motion) / |GT centre motion|^2 (1 = follows GT).
Reported: the gain distribution; for the same GT id in two consecutive qualifying intervals,
the Spearman correlation of their gains and the median |gain(n) - gain(n-1)|; the share of
qualifying intervals whose previous interval of the same id also qualified; and the share of
between-id variance (one-way ANOVA ICC(1) over ids with >= 3 qualifying intervals); and the gain
by the lowest LK confidence (`flow_box`'s share of kept grid points) over the interval.

Usage: PYTHONPATH=. python research/diagnostics/d12_lk_gain_consistency.py SEQ...
"""
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from sdb.track import flow_box, load_gray_sized

DATA = Path("data/sportsmot/train")
K = 12
MIN_MOVE = 0.15


def load_gt(seq):
    g = np.loadtxt(DATA / seq / "gt" / "gt.txt", delimiter=",")
    by = defaultdict(dict)
    for r in g:
        by[int(r[0])][int(r[1])] = np.array([r[2], r[3], r[2] + r[4], r[3] + r[5]], np.float32)
    return by


def centre(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def one(seq):
    gt = load_gt(seq)
    files = sorted((DATA / seq / "img1").glob("*.jpg"))
    out = []  # (seq, id, interval index, gain or nan if not qualifying)
    for n_int, t0 in enumerate(range(1, len(files) - K + 1, K)):
        ids = list(gt.get(t0, {}))
        if not ids:
            continue
        b0 = np.stack([gt[t0][i] for i in ids])
        lk = b0.copy()
        cmin = np.ones(len(ids))
        prev, _ = load_gray_sized(files[t0 - 1])
        for k in range(1, K + 1):
            cur, _ = load_gray_sized(files[t0 + k - 1])
            for n in range(len(ids)):
                lk[n], c, _ = flow_box(prev, cur, lk[n])
                cmin[n] = min(cmin[n], c)
            prev = cur
        for n, i in enumerate(ids):
            g = gt.get(t0 + K, {}).get(i)
            if g is None:
                continue
            m = centre(g) - centre(b0[n])
            side = np.sqrt((b0[n, 2] - b0[n, 0]) * (b0[n, 3] - b0[n, 1]))
            gain = float((centre(lk[n]) - centre(b0[n])) @ m / (m @ m)) \
                if np.linalg.norm(m) >= MIN_MOVE * side else float("nan")
            out.append((seq, i, n_int, gain, cmin[n]))
    return out


def main():
    seqs = sys.argv[1:]
    with Pool(4) as p:
        rows = [r for o in p.map(one, seqs) for r in o]
    by = {(s, i, n): g for s, i, n, g, _ in rows}
    conf = {(s, i, n): c for s, i, n, _, c in rows}
    q = np.array([g for g in by.values() if not np.isnan(g)])
    print(f"SportsMOT train, {len(seqs)} sequences; K {K}; consecutive intervals; "
          f"moved >= {MIN_MOVE} side")
    print(f"intervals with the id present at t0 and t0+K: {len(by)}; qualifying (moved): {len(q)}")
    print("gain quantiles 10/25/50/75/90: "
          + " ".join(f"{v:.3f}" for v in np.percentile(q, [10, 25, 50, 75, 90]))
          + f"; mean {q.mean():.3f}")
    pairs = [(by[(s, i, n - 1)], g) for (s, i, n), g in by.items()
             if not np.isnan(g) and not np.isnan(by.get((s, i, n - 1), np.nan))]
    p = np.array(pairs)
    print(f"qualifying intervals whose previous interval (same id) qualified: "
          f"{len(p)} of {len(q)} ({len(p) / len(q):.3f})")
    rho = spearmanr(p[:, 0], p[:, 1])
    print(f"consecutive pairs: Spearman {rho.statistic:.3f} (p {rho.pvalue:.2g}); median "
          f"|gain(n) - gain(n-1)| {np.median(np.abs(p[:, 1] - p[:, 0])):.3f}; median |gain(n) - "
          f"median gain| {np.median(np.abs(p[:, 1] - np.median(q))):.3f}")
    print("by the lowest LK confidence (share of grid points kept) over the interval:")
    for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 0.9), (0.9, 1.01)):
        v = np.array([g for key, g in by.items() if not np.isnan(g) and lo <= conf[key] < hi])
        if len(v):
            print(f"  conf [{lo:.2f}, {hi:.2f}): n {len(v)} ({len(v) / len(q):.3f}); gain median "
                  f"{np.median(v):.3f}; share gain < 0.5 {np.mean(v < 0.5):.3f}")
    grp = defaultdict(list)
    for (s, i, _), g in by.items():
        if not np.isnan(g):
            grp[(s, i)].append(g)
    groups = [np.array(v) for v in grp.values() if len(v) >= 3]
    allv = np.concatenate(groups)
    k_bar = len(allv) / len(groups)
    msb = sum(len(v) * (v.mean() - allv.mean()) ** 2 for v in groups) / (len(groups) - 1)
    msw = sum(((v - v.mean()) ** 2).sum() for v in groups) / (len(allv) - len(groups))
    icc = (msb - msw) / (msb + (k_bar - 1) * msw)
    print(f"ids with >= 3 qualifying intervals: {len(groups)} ({len(allv)} intervals); "
          f"ICC(1) {icc:.3f}")


if __name__ == "__main__":
    main()
