"""Goal 08 direction 2 grounding (exploratory dev, SportsMOT train; dev GT read for diagnosis only;
existing LK step, no new carrier): when LK under-follows a person, is its box motion pulled
towards the background motion?

As research/diagnostics/d12_lk_gain_consistency.py: GT boxes at t0 = 1, 13, 25, ... carried
K = 12 frames by `flow_box`; intervals where the GT centre moved >= 0.15 of the box side. In
addition, per frame the background motion is the median LK displacement (forward-backward
checked, as flow_box) of a 24 x 14 grid over the whole frame, keeping points outside every GT box
of the previous frame; summed over the interval (bg). For each interval: L = LK centre motion,
G = GT centre motion. Reported, overall and for intervals with projection gain < 0.5 ("lagging"):
the share where |L - bg| < |L - G| (L closer to the background than to the person); the median
|bg| / |G|; and the projection gain of G onto bg ((bg . G) / |G|^2).

Usage: PYTHONPATH=. python research/diagnostics/goal08_lk_background_pull.py SEQ...
"""
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from sdb.track import FB_MAX, FLOW_SCALE, LK_PARAMS, flow_box, load_gray_sized

DATA = Path("data/sportsmot/train")
K = 12
MIN_MOVE = 0.15
GX, GY = 24, 14


def load_gt(seq):
    g = np.loadtxt(DATA / seq / "gt" / "gt.txt", delimiter=",")
    by = defaultdict(dict)
    for r in g:
        by[int(r[0])][int(r[1])] = np.array([r[2], r[3], r[2] + r[4], r[3] + r[5]], np.float32)
    return by


def centre(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def bg_motion(prev, cur, boxes):
    """Median forward-backward-checked LK displacement (full-res px) of grid points outside boxes."""
    h, w = prev.shape
    gx = np.linspace(0.03 * w, 0.97 * w, GX)
    gy = np.linspace(0.03 * h, 0.97 * h, GY)
    p0 = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2).astype(np.float32)
    if len(boxes):
        b = np.asarray(boxes, np.float32) * FLOW_SCALE
        inside = ((p0[:, None, 0] >= b[None, :, 0]) & (p0[:, None, 0] <= b[None, :, 2])
                  & (p0[:, None, 1] >= b[None, :, 1]) & (p0[:, None, 1] <= b[None, :, 3])).any(1)
        p0 = p0[~inside]
    if len(p0) < 8:
        return np.zeros(2)
    p0 = p0.reshape(-1, 1, 2)
    p1, s1, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, **LK_PARAMS)
    pb, s2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **LK_PARAMS)
    ok = (s1.ravel() == 1) & (s2.ravel() == 1) & (np.linalg.norm((p0 - pb).reshape(-1, 2), axis=1) < FB_MAX)
    if ok.sum() < 8:
        return np.zeros(2)
    return np.median((p1 - p0).reshape(-1, 2)[ok], axis=0) / FLOW_SCALE


def one(seq):
    gt = load_gt(seq)
    files = sorted((DATA / seq / "img1").glob("*.jpg"))
    out = []  # (gain, closer_to_bg, |bg|/|G|, bg_gain)
    for t0 in range(1, len(files) - K + 1, K):
        ids = list(gt.get(t0, {}))
        if not ids:
            continue
        b0 = np.stack([gt[t0][i] for i in ids])
        lk = b0.copy()
        bg = np.zeros(2)
        prev, _ = load_gray_sized(files[t0 - 1])
        for k in range(1, K + 1):
            cur, _ = load_gray_sized(files[t0 + k - 1])
            bg += bg_motion(prev, cur, list(gt.get(t0 + k - 1, {}).values()))
            for n in range(len(ids)):
                lk[n] = flow_box(prev, cur, lk[n])[0]
            prev = cur
        for n, i in enumerate(ids):
            g = gt.get(t0 + K, {}).get(i)
            if g is None:
                continue
            G = centre(g) - centre(b0[n])
            side = np.sqrt((b0[n, 2] - b0[n, 0]) * (b0[n, 3] - b0[n, 1]))
            if np.linalg.norm(G) < MIN_MOVE * side:
                continue
            L = centre(lk[n]) - centre(b0[n])
            out.append((float(L @ G / (G @ G)), bool(np.linalg.norm(L - bg) < np.linalg.norm(L - G)),
                        float(np.linalg.norm(bg) / np.linalg.norm(G)), float(bg @ G / (G @ G))))
    return out


def main():
    seqs = sys.argv[1:]
    with Pool(4) as p:
        r = np.array([x for o in p.map(one, seqs) for x in o])
    print(f"SportsMOT train, {len(seqs)} sequences; K {K}; moved >= {MIN_MOVE} side; "
          f"background grid {GX}x{GY} outside GT boxes")
    for name, m in (("all moved intervals", np.ones(len(r), bool)), ("lagging (gain < 0.5)", r[:, 0] < 0.5),
                    ("following (gain >= 0.8)", r[:, 0] >= 0.8)):
        s = r[m]
        print(f"{name}: n {len(s)}; LK motion closer to background than to GT: {s[:, 1].mean():.3f}; "
              f"median |bg|/|G| {np.median(s[:, 2]):.3f}; median projection of bg on G {np.median(s[:, 3]):.3f}")


if __name__ == "__main__":
    main()
