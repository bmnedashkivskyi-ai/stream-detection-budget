"""D16 dev diagnostic (exploratory, SportsMOT train only): how VitTrack's tracking score relates to
identity jumps of the carried box, to choose attempt 02's min_score.

Runs the "sot" carrier with configs/d16_attempt01.json (min_score 0.0) on the given train sequences,
stride 12 phase 0, with every tracker wrapped to record each update: its score and the box before
and after. Per update, the box before (frame t-1) and after (frame t) are matched to the ground truth
of their frame (best IoU >= 0.5). A "jump" is an update whose before and after boxes match different
GT ids; "kept" is an update whose before and after match the same GT id. Prints, per score bin, the
counts of all updates, jumps and kept, and the share of each that a threshold at the bin's upper edge
would reject (cumulative). No TrackEval metric is computed.
Usage: .venv/bin/python research/diagnostics/d16_score_diag.py SEQ [SEQ ...]
"""
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

import sdb.track as T

DATA = Path("data/sportsmot/train")
DETS = Path("runs/dets/sportsmot_train")
BINS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]


def gt_by_frame(seq):
    g = np.loadtxt(DATA / seq / "gt" / "gt.txt", delimiter=",")
    out = defaultdict(list)
    for r in g:
        out[int(r[0])].append((int(r[1]), r[2], r[3], r[2] + r[4], r[3] + r[5]))
    return {f: (np.array([v[0] for v in L]), np.array([v[1:] for v in L], np.float32)) for f, L in out.items()}


def gt_id(gt, f, xywh):
    if f not in gt:
        return None
    ids, boxes = gt[f]
    x, y, w, h = xywh
    iou = T.iou_matrix(np.array([[x, y, x + w, y + h]], np.float32), boxes)[0]
    j = int(np.argmax(iou))
    return int(ids[j]) if iou[j] >= 0.5 else None


def run(seq):
    frame = [0]
    rec = []
    real_imread = cv2.imread

    def imread(path, *a, **k):
        frame[0] = int(Path(path).stem)
        return real_imread(path, *a, **k)

    class Wrap:
        def __init__(self, inner):
            self.inner, self.last = inner, None

        def init(self, img, box):
            self.inner.init(img, box)
            self.last = tuple(box)

        def update(self, img):
            ok, box = self.inner.update(img)
            rec.append((frame[0], float(self.inner.getTrackingScore()), self.last, tuple(box), bool(ok)))
            self.last = tuple(box)
            return ok, box

        def getTrackingScore(self):
            return self.inner.getTrackingScore()

    cv2.imread = imread
    real_make = T._sot_tracker
    T._sot_tracker = lambda model: Wrap(real_make(model))
    cfg, _ = T.parse_sot_config(Path("configs/d16_attempt01.json"))
    files = sorted((DATA / seq / "img1").glob("*.jpg"))
    dets = dict(np.load(DETS / f"{seq}.npz"))
    T.run_sequence(files, dets, T.stride_schedule(12, 0), carrier="sot", carrier_cfg=cfg)
    gt = gt_by_frame(seq)
    out = []
    for f, score, before, after, ok in rec:
        if before is None or not ok:
            continue
        a, b = gt_id(gt, f - 1, before), gt_id(gt, f, after)
        out.append((score, a is not None and b is not None and a != b,
                    a is not None and a == b))
    return seq, out


if __name__ == "__main__":
    cv2.setNumThreads(1)
    with Pool(len(sys.argv[1:])) as p:
        res = p.map(run, sys.argv[1:])
    allrec = []
    for seq, out in res:
        n, j = len(out), sum(o[1] for o in out)
        print(f"{seq}: updates {n} jumps {j} ({j / max(n, 1):.4f})")
        allrec += out
    s = np.array([o[0] for o in allrec])
    jump = np.array([o[1] for o in allrec])
    kept = np.array([o[2] for o in allrec])
    print(f"all: updates {len(s)} jumps {int(jump.sum())} same-id {int(kept.sum())}")
    print("bin | updates | jumps | same-id | cum. share of jumps below upper edge | cum. share of same-id below upper edge")
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (s >= lo) & (s < hi)
        print(f"[{lo:.1f},{min(hi, 1.0):.1f}) | {int(m.sum())} | {int((m & jump).sum())} | {int((m & kept).sum())} | "
              f"{(jump & (s < hi)).sum() / max(jump.sum(), 1):.3f} | {(kept & (s < hi)).sum() / max(kept.sum(), 1):.3f}")
