# Does LK point-survival confidence predict box error? Dev data, phase-0 stride 16.
# Per track-frame: conf, IoU with best GT box; per track: conf on first frame after a call.
import sys, numpy as np, cv2
from pathlib import Path
sys.path.insert(0, "/home/consul/prjs/stream-detection-budget")
from sdb.track import run_sequence, stride_schedule, iou_matrix
cv2.setNumThreads(1)
seq = sys.argv[1]
files = sorted(Path(f"data/dancetrack/train1/{seq}/img1").glob("*.jpg"))
dets = dict(np.load(f"runs/dets/train1/{seq}.npz"))
gt = np.loadtxt(f"data/dancetrack/train1/{seq}/gt/gt.txt", delimiter=",")
gtb = {}
for f in np.unique(gt[:, 0]).astype(int):
    g = gt[gt[:, 0] == f]
    gtb[f] = np.c_[g[:, 2], g[:, 3], g[:, 2] + g[:, 4], g[:, 3] + g[:, 5]]
base = stride_schedule(16, 0)
rec = []
def sched(st):
    if len(st.track_boxes):
        iou = iou_matrix(st.track_boxes, gtb.get(st.frame, np.zeros((0, 4)))).max(axis=1) \
            if st.frame in gtb else np.zeros(len(st.track_boxes))
        for c, i in zip(st.track_confs, iou):
            rec.append((st.frame, st.frames_since_call, c, i))
    return base(st)
run_sequence(files, dets, sched)
a = np.array(rec)
conf, iou, since = a[:, 2], a[:, 3], a[:, 1]
low = conf < 0.546875
from scipy.stats import spearmanr
print(seq, f"n={len(a)} spearman(conf,IoU)={spearmanr(conf, iou)[0]:.3f} "
      f"spearman(since,IoU)={spearmanr(since, iou)[0]:.3f} "
      f"meanIoU low={iou[low].mean():.3f} high={iou[~low].mean():.3f} "
      f"P(IoU<0.5|low)={(iou[low]<0.5).mean():.2f} P(IoU<0.5|high)={(iou[~low]<0.5).mean():.2f} "
      f"P(low | since<=1)={low[since<=1].mean():.2f}")
