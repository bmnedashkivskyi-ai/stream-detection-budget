"""D10 sanity check of the SportsMOT train R50 cache against GT (no tracker).

Every 9th train sequence (sorted), every 10th frame, detections with score >= 0.5:
recall and precision at IoU 0.5, with det frame = GT frame (offset 0) and det frame =
GT frame - 1 (offset 1). Purpose: rule out a frame or coordinate offset behind the low
LK base HOTA/MOTA; offset 0 must be best. Run: .venv/bin/python research/diagnostics/d10_det_precision.py
"""
import os
import numpy as np


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    A = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); B = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (A[:, None] + B[None] - inter)


for s in sorted(os.listdir("data/sportsmot/train"))[::9]:
    z = np.load(f"runs/dets/sportsmot_train/{s}.npz")
    g = np.loadtxt(f"data/sportsmot/train/{s}/gt/gt.txt", delimiter=",")
    keep = z["scores"] >= 0.5
    frames = range(1, int(z["n_frames"]) + 1, 10)
    out = []
    for off in (0, 1):
        tp = ng = nd = 0
        for f in frames:
            G = g[g[:, 0] == f][:, 2:6].copy(); G[:, 2:] += G[:, :2]
            D = z["boxes"][keep & (z["frame"] == f - off)]
            ng += len(G); nd += len(D)
            if len(G) and len(D):
                tp += int((iou(G, D).max(1) >= 0.5).sum())
        out.append(f"offset {off}: recall {tp / ng:.3f} precision {tp / max(nd, 1):.3f}")
    print(s, "|", " | ".join(out), f"| GT per frame {ng / len(frames):.1f}")
