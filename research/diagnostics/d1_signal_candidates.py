# Which per-track quantity, already exposed by FrameState, predicts box error?
# Dev data, phase-0 stride 16, dev GT. Diagnosis only: no schedule run, no HOTA.
import sys, numpy as np, cv2
from pathlib import Path
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sdb.track import run_sequence, stride_schedule, iou_matrix
cv2.setNumThreads(1)
seq = sys.argv[1]
root = Path(__file__).resolve().parents[2]
files = sorted((root / f"data/dancetrack/train1/{seq}/img1").glob("*.jpg"))
dets = dict(np.load(root / f"runs/dets/train1/{seq}.npz"))
gt = np.loadtxt(root / f"data/dancetrack/train1/{seq}/gt/gt.txt", delimiter=",")
gtb = {int(f): np.c_[g[:, 2], g[:, 3], g[:, 2] + g[:, 4], g[:, 3] + g[:, 5]]
       for f in np.unique(gt[:, 0]) for g in [gt[gt[:, 0] == f]]}
base = stride_schedule(16, 0)
rec = []
def sched(st):
    n = len(st.track_boxes)
    if n and st.frame in gtb:
        iou_gt = iou_matrix(st.track_boxes, gtb[st.frame]).max(axis=1)
        tt = iou_matrix(st.track_boxes, st.track_boxes); np.fill_diagonal(tt, 0)
        crowd = tt.max(axis=1) if n > 1 else np.zeros(n)
        for k in range(n):
            fb = st.track_fb[k]; fin = fb[np.isfinite(fb)]
            med_fb = float(np.median(fin)) if len(fin) else 99.0
            rec.append((st.frames_since_call, st.track_confs[k], med_fb, crowd[k], iou_gt[k]))
    return base(st)
run_sequence(files, dets, sched)
a = np.array(rec)
y = a[:, 4]
names = ["since", "conf", "med_fb", "crowd"]
print(seq, f"n={len(a)}", " ".join(f"{nm}={spearmanr(a[:, i], y)[0]:+.3f}" for i, nm in enumerate(names)))
