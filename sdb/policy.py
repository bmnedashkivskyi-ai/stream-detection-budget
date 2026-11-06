"""Online features and the box-error label of the learned call policy (D6).

features(st, fstate) is computed only from the FrameState the schedule sees
(reported tracks, their AppSignal confidences, FB errors, image size) and from
the extractor's own past state held in FeatureState. It never reads GT or
future frames. GT is used only by box_error / load_gt, i.e. for labels.

How the extractor learns that a detector call happened: run_sequence sets
frames_since_call = 0 on the frame after a call (and on frame 2, after the
forced call at frame 1). So features() treats a FrameState with
frames_since_call == 0 as "a call happened on the previous frame" and takes the
snapshot of the reported tracks on that frame (ids, centres, count) as the
state at the last call. That is the first post-call view of the tracks: boxes
as set by the call plus one flow step. features() must therefore be called on
every frame the schedule is consulted (frames >= 2), including call frames.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from sdb.track import FrameState, iou_matrix

APP_THR = 0.811842942237854   # fraction-below threshold of feature 7
PAIR_IOU = 0.3
FB_CLIP = 10.0                # px; caps inf / failed-point FB errors so features stay finite
N_FEATURES = 13


@dataclass
class FeatureState:
    """Per-track state at the last call: n_tracks and centres by track id."""
    n_at_call: int = 0
    centres: dict[int, np.ndarray] = field(default_factory=dict)


def _fb_median(fb: np.ndarray) -> float:
    fb = np.asarray(fb, np.float64)
    if fb.size == 0:
        return 0.0
    return float(np.median(np.clip(np.nan_to_num(fb, nan=FB_CLIP, posinf=FB_CLIP), 0.0, FB_CLIP)))


def features(st: FrameState, fstate: FeatureState) -> np.ndarray:
    boxes = np.asarray(st.track_boxes, np.float64).reshape(-1, 4)
    n = len(boxes)
    centres = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2]
    heights = boxes[:, 3] - boxes[:, 1]
    if st.frames_since_call == 0:   # a call happened on the previous frame
        fstate.n_at_call = n
        fstate.centres = {int(i): centres[k].copy() for k, i in enumerate(st.track_ids)}
    x = np.zeros(N_FEATURES, np.float64)
    x[0] = st.frames_since_call + 1
    x[1] = n
    x[2] = n - fstate.n_at_call
    x[6] = 1.0
    if n:
        c = np.asarray(st.track_confs, np.float64)
        x[3], x[4], x[5] = c.min(), c.mean(), np.percentile(c, 10)
        x[6] = float((c < APP_THR).mean())
        meds = np.array([_fb_median(fb) for fb in st.track_fb])
        x[7], x[8] = np.median(meds), meds.max()
        if n >= 2:
            iou = iou_matrix(boxes.astype(np.float32), boxes.astype(np.float32)).astype(np.float64)
            iu = iou[np.triu_indices(n, 1)]
            x[9], x[10] = iu.max(), float((iu > PAIR_IOU).sum())
        if st.image_size[1] > 0:
            x[11] = heights.mean() / st.image_size[1]
        d = [np.linalg.norm(centres[k] - fstate.centres[int(i)]) / max(heights[k], 1e-9)
             for k, i in enumerate(st.track_ids) if int(i) in fstate.centres]
        x[12] = float(np.mean(d)) if d else 0.0
    return x


def box_error(gt_boxes: np.ndarray, rep_boxes: np.ndarray) -> float:
    """1 - mean over GT boxes of the best IoU with any reported box; 0 without GT."""
    gt = np.asarray(gt_boxes, np.float32).reshape(-1, 4)
    if len(gt) == 0:
        return 0.0
    rep = np.asarray(rep_boxes, np.float32).reshape(-1, 4)
    if len(rep) == 0:
        return 1.0
    return float(1.0 - iou_matrix(gt, rep).max(axis=1).astype(np.float64).mean())


def load_gt(seq_dir: Path) -> dict[int, np.ndarray]:
    """gt.txt (MOT, 1-based frames, x,y,w,h) -> {frame: (n,4) float32 x1,y1,x2,y2}."""
    g = np.loadtxt(Path(seq_dir) / "gt" / "gt.txt", delimiter=",", ndmin=2)
    return {int(f): np.c_[x[:, 2], x[:, 3], x[:, 2] + x[:, 4], x[:, 3] + x[:, 5]].astype(np.float32)
            for f in np.unique(g[:, 0]) for x in [g[g[:, 0] == f]]}
