"""D28 (Goal 22): per-video recall and precision of the light detector (0.5) and RT-DETR (0.6) against
the scored GT of each external set, by GT box height (OC-204).

Sets and videos come from the original D10 runs' meta (results/d24_pp22_d10.csv, d26_motsynth_d10.csv,
d27_caltech_d10.csv): --data, --seqs, --dets (RT-DETR cache), --light-dets, --eval-frames, --eval-gt.
Scored frames: keyframes.json[seq]; the eval-GT tree numbers them 1..K in that order (PersonPath22) or
1..900 as the frames themselves (MOTSynth, Caltech).

Matching per frame: Hungarian on IoU, a pair counts at IoU >= 0.5, against class-1 GT boxes. Detections
that match a distractor box (class 2, 7, 8 or 12) at IoU >= 0.5 (Hungarian, after the class-1 matching,
among the unmatched detections) are removed before precision. Height bins on GT boxes: < 50, 50-100,
>= 100 px.

Usage: .venv/bin/python research/diagnostics/d28_detector_quality.py > research/diagnostics/d28_detector_quality.csv
"""
import csv
import json
import sys
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

ORIG = {"PersonPath22": "results/d24_pp22_d10.csv", "MOTSynth": "results/d26_motsynth_d10.csv",
        "Caltech": "results/d27_caltech_d10.csv"}
THR = {"light": 0.5, "rtdetr": 0.6}
DISTRACT = {2, 7, 8, 12}
BINS = (("lt50", 0, 50), ("50to100", 50, 100), ("ge100", 100, float("inf")))
IOU = 0.5


def args_of(meta):
    a = json.load(open(meta))["argv"][1:]
    out, i = {}, 0
    while i < len(a):
        if a[i] == "--seqs":
            j = i + 1
            while j < len(a) and not a[j].startswith("--"):
                j += 1
            out["seqs"] = a[i + 1:j]
            i = j
            continue
        if a[i].startswith("--") and i + 1 < len(a) and not a[i + 1].startswith("--"):
            out[a[i][2:]] = a[i + 1]
            i += 2
            continue
        i += 1
    return out


def iou(a, b):  # a (n,4), b (m,4) as x, y, w, h
    ax2, ay2, bx2, by2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, 0][:, None], b[:, 0][None]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, 1][:, None], b[:, 1][None]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def match(a, b):  # boolean matched masks for a and b at IoU >= IOU, one-to-one maximising IoU
    ma, mb = np.zeros(len(a), bool), np.zeros(len(b), bool)
    if len(a) and len(b):
        m = iou(a, b)
        r, c = linear_sum_assignment(-m)
        ok = m[r, c] >= IOU
        ma[r[ok]] = True
        mb[c[ok]] = True
    return ma, mb


def det_boxes(path, thr):
    with np.load(path, allow_pickle=False) as z:
        boxes, scores, frame = z["boxes"], z["scores"], z["frame"]
    keep = scores >= thr
    boxes, frame = boxes[keep], frame[keep]
    xywh = np.stack([boxes[:, 0], boxes[:, 1], boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]], 1)
    out = defaultdict(list)
    for f, b in zip(frame.tolist(), xywh):
        out[int(f)].append(b)
    return {f: np.array(v) for f, v in out.items()}


def gt_rows(path, frames):  # {original frame: (ped boxes, distractor boxes)}
    ped, dis = defaultdict(list), defaultdict(list)
    for line in open(path):
        w = line.strip().split(",")
        if len(w) < 8:
            continue
        k, cls = int(float(w[0])), int(float(w[7]))
        f = frames[k - 1]
        box = [float(x) for x in w[2:6]]
        if cls == 1:
            ped[f].append(box)
        elif cls in DISTRACT:
            dis[f].append(box)
    return ped, dis


def main():
    wr = csv.writer(sys.stdout)
    head = ["set", "seq", "detector", "gt", "recall", "dets", "precision"]
    for b, _, _ in BINS:
        head += [f"gt_{b}", f"recall_{b}"]
    wr.writerow(head)
    for name, orig in ORIG.items():
        a = args_of(orig + ".meta.json")
        kf = json.load(open(a["eval-frames"]))
        caches = {"light": a["light-dets"], "rtdetr": a["dets"]}
        for seq in a["seqs"]:
            frames = list(kf[seq])
            ped, dis = gt_rows(f"{a['eval-gt']}/{seq}/gt/gt.txt", frames)
            for det, d in caches.items():
                dets = det_boxes(f"{d}/{seq}.npz", THR[det])
                n_gt = n_hit = n_det = n_tp = 0
                bin_gt, bin_hit = defaultdict(int), defaultdict(int)
                for f in frames:
                    g = np.array(ped.get(f, []), float).reshape(-1, 4)
                    x = dets.get(f, np.zeros((0, 4)))
                    mg, mx = match(g, x)
                    n_gt += len(g)
                    n_hit += int(mg.sum())
                    rest = x[~mx]
                    if len(rest) and f in dis:
                        _, md = match(np.array(dis[f], float).reshape(-1, 4), rest)
                        rest_n = len(rest) - int(md.sum())
                    else:
                        rest_n = len(rest)
                    n_det += int(mx.sum()) + rest_n
                    n_tp += int(mx.sum())
                    for b, lo, hi in BINS:
                        sel = (g[:, 3] >= lo) & (g[:, 3] < hi)
                        bin_gt[b] += int(sel.sum())
                        bin_hit[b] += int((sel & mg).sum())
                row = [name, seq, det, n_gt, f"{n_hit / n_gt:.6f}" if n_gt else "",
                       n_det, f"{n_tp / n_det:.6f}" if n_det else ""]
                for b, _, _ in BINS:
                    row += [bin_gt[b], f"{bin_hit[b] / bin_gt[b]:.6f}" if bin_gt[b] else ""]
                wr.writerow(row)


if __name__ == "__main__":
    main()
