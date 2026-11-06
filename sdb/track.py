"""Cheap tracker between detector calls, plus association at detector calls.

Between detector calls each box is moved by Lucas-Kanade optical flow
(median-flow style): a grid of points inside the box is tracked forward
and backward, points with forward-backward error above FB_MAX are dropped,
and the box moves by the median displacement and scales by the median
ratio of pairwise point distances. Each track carries a confidence equal
to the fraction of its grid points that survived the last flow step.

At a detector call, tracks and detections (score >= DET_SCORE) are matched
by IoU with the Hungarian algorithm (IoU >= IOU_MATCH). A matched track
takes the detection box; an unmatched detection starts a new track; a
track unmatched for MAX_MISSES consecutive detector calls is removed.

A schedule decides on which frames the detector is called. Only cached
detections on those frames are visible to the tracker.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

# Fixed before any measurement (Design Note of direction 1 records them).
DET_SCORE = 0.5
IOU_MATCH = 0.3
MAX_MISSES = 2
GRID = 8            # GRID x GRID points per box
FB_MAX = 1.0        # px, at flow resolution
FLOW_SCALE = 0.5    # frames are downscaled by this factor for flow
MIN_POINTS = 4      # fewer surviving points: the box is not moved
LK_PARAMS = dict(winSize=(15, 15), maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between boxes a (N,4) and b (M,4) in x1,y1,x2,y2."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0).astype(np.float32)


def match(tracks: np.ndarray, dets: np.ndarray, thr: float = IOU_MATCH):
    """Hungarian matching on IoU. Returns (pairs, unmatched_tracks, unmatched_dets)."""
    iou = iou_matrix(tracks, dets)
    if iou.size == 0:
        return [], list(range(len(tracks))), list(range(len(dets)))
    r, c = linear_sum_assignment(-iou)
    pairs = [(i, j) for i, j in zip(r, c) if iou[i, j] >= thr]
    mt = {i for i, _ in pairs}
    md = {j for _, j in pairs}
    return (pairs, [i for i in range(len(tracks)) if i not in mt],
            [j for j in range(len(dets)) if j not in md])


def flow_box(prev: np.ndarray, cur: np.ndarray, box: np.ndarray, s: float = FLOW_SCALE
             ) -> tuple[np.ndarray, float, np.ndarray]:
    """Move one box (full-res coords) from gray frame prev to cur (both at scale s).

    Returns (new_box, confidence in [0, 1], per-point forward-backward error)."""
    x1, y1, x2, y2 = box * s
    w, h = x2 - x1, y2 - y1
    if w < 2 or h < 2:
        return box.copy(), 0.0, np.full(GRID * GRID, np.inf, np.float32)
    gx = np.linspace(x1 + 0.1 * w, x2 - 0.1 * w, GRID)
    gy = np.linspace(y1 + 0.1 * h, y2 - 0.1 * h, GRID)
    p0 = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 1, 2).astype(np.float32)
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, **LK_PARAMS)
    p0b, st2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **LK_PARAMS)
    fb = np.linalg.norm((p0 - p0b).reshape(-1, 2), axis=1).astype(np.float32)
    ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < FB_MAX)
    conf = float(ok.mean())
    if ok.sum() < MIN_POINTS:
        return box.copy(), conf, fb
    a, b = p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok]
    d = np.median(b - a, axis=0)
    i, j = np.triu_indices(len(a), 1)
    da = np.linalg.norm(a[i] - a[j], axis=1)
    db = np.linalg.norm(b[i] - b[j], axis=1)
    valid = da > 1e-3
    scale = float(np.median(db[valid] / da[valid])) if valid.any() else 1.0
    scale = float(np.clip(scale, 0.8, 1.25))
    cx, cy = (x1 + x2) / 2 + d[0], (y1 + y2) / 2 + d[1]
    nb = np.array([cx - w * scale / 2, cy - h * scale / 2,
                   cx + w * scale / 2, cy + h * scale / 2], np.float32) / s
    return nb, conf, fb


@dataclass
class Track:
    tid: int
    box: np.ndarray
    conf: float = 1.0
    misses: int = 0
    fb: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))


@dataclass
class FrameState:
    """What a schedule may look at before deciding to call the detector."""
    frame: int                       # 1-based index of the frame being processed
    frames_since_call: int
    track_confs: list[float] = field(default_factory=list)
    # Only reported tracks (misses == 0), same order as track_confs.
    track_boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    track_fb: list[np.ndarray] = field(default_factory=list)  # per-point FB error, last flow step
    image_size: tuple[int, int] = (0, 0)  # (width, height) of the full-resolution frame
    n_frames: int = 0                # frames in the sequence; 0 = not supplied (hand-built state)
    track_ids: list[int] = field(default_factory=list)  # ids of the reported tracks, same order


Schedule = Callable[[FrameState], bool]


def stride_schedule(k: int, phase: int = 0) -> Schedule:
    """Call the detector on frames 1+phase, 1+phase+k, ... (frame 1 is always called)."""
    return lambda st: (st.frame - 1) % k == phase % k


def load_gray_sized(path: Path, s: float = FLOW_SCALE) -> tuple[np.ndarray, tuple[int, int]]:
    """Gray frame at scale s, and the full-resolution (width, height)."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(path)
    size = (img.shape[1], img.shape[0])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), size


def load_gray(path: Path, s: float = FLOW_SCALE) -> np.ndarray:
    return load_gray_sized(path, s)[0]


def run_sequence(frame_files: list[Path], dets: dict, schedule: Schedule,
                 signal=None, timing: dict | None = None):
    """Track one sequence. dets: npz-like with boxes, scores, frame.

    Returns (rows, n_calls) where rows are MOT rows
    (frame, id, x, y, w, h, conf).

    signal (optional) only supplies the confidences the schedule sees; it never
    changes boxes, IDs or association, and rows keep the point-survival conf.
    Frame t >= 2: flow step, then confs = signal.on_frame(t, path, reported
    tracks); after a detector call, signal.on_match(t, path, pairs) with
    (track, detection box) for each matched and each new track (skipped when
    there are none). With signal=None the output is that of the signal-free
    tracker. timing["flow_ms"] gets the flow step time of each frame (about 0 on
    frame 1); it never enters rows."""
    by_frame: dict[int, np.ndarray] = {}
    keep = dets["scores"] >= DET_SCORE
    for f in np.unique(dets["frame"][keep]):
        by_frame[int(f)] = dets["boxes"][keep & (dets["frame"] == f)]
    tracks: list[Track] = []
    next_id = 1
    rows = []
    n_calls = 0
    since = 0
    prev = None
    flow_ms = timing.setdefault("flow_ms", []) if timing is not None else None
    for t, path in enumerate(frame_files, start=1):
        cur, size = load_gray_sized(path)
        t0 = time.perf_counter()
        if prev is not None:
            for tr in tracks:
                tr.box, tr.conf, tr.fb = flow_box(prev, cur, tr.box)
        if flow_ms is not None:
            flow_ms.append((time.perf_counter() - t0) * 1000.0)
        rep = [tr for tr in tracks if tr.misses == 0]
        if signal is not None and t >= 2:
            confs = [float(c) for c in signal.on_frame(t, path, rep)]
        else:
            confs = [tr.conf for tr in rep]
        st = FrameState(frame=t, frames_since_call=since,
                        track_confs=confs,
                        track_boxes=np.array([tr.box for tr in rep], np.float32).reshape(-1, 4),
                        track_fb=[tr.fb for tr in rep], image_size=size,
                        n_frames=len(frame_files),
                        track_ids=[tr.tid for tr in rep])
        pairs_sig: list = []
        if t == 1 or schedule(st):
            n_calls += 1
            since = 0
            d = by_frame.get(t, np.zeros((0, 4), np.float32))
            tb = np.array([tr.box for tr in tracks], np.float32).reshape(-1, 4)
            pairs, ut, ud = match(tb, d)
            for i, j in pairs:
                tracks[i].box = d[j].copy()
                tracks[i].conf = 1.0
                tracks[i].misses = 0
                pairs_sig.append((tracks[i], d[j]))
            for i in ut:
                tracks[i].misses += 1
            tracks = [tr for tr in tracks if tr.misses <= MAX_MISSES]
            for j in ud:
                tracks.append(Track(next_id, d[j].copy()))
                pairs_sig.append((tracks[-1], d[j]))
                next_id += 1
        else:
            since += 1
        if signal is not None and pairs_sig:
            signal.on_match(t, path, pairs_sig)
        for tr in tracks:
            if tr.misses == 0:  # do not report tracks unconfirmed at the last call
                x1, y1, x2, y2 = tr.box
                rows.append((t, tr.tid, x1, y1, x2 - x1, y2 - y1, tr.conf))
        prev = cur
    return rows, n_calls


def write_mot(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for f, i, x, y, w, h, c in rows:
            fh.write(f"{f},{i},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{c:.3f},-1,-1,-1\n")
