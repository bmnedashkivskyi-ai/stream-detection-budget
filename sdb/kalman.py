"""SORT-style Kalman tracker: a drop-in alternative to the LK tracker in sdb.track.

State (cx, cy, a, h, vcx, vcy, va, vh), constant velocity, dt = 1 frame, with
a = w / h. Noise scales with the current mean height h (the ByteTrack
KalmanFilterXYAH parametrisation, written here from the equations).

Tracks are predicted on every frame from frame 2. At a detector call the
predicted boxes are matched to detections (score >= DET_SCORE) by IoU
(Hungarian, >= IOU_MATCH); matched tracks are updated, unmatched tracks get a
miss, unmatched detections start tracks. Only tracks with misses == 0 and a
predicted height above 1 px are reported. An optional signal observes the
tracks but never influences association or rows.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from sdb.track import (DET_SCORE, IOU_MATCH, MAX_MISSES, FrameState, Schedule,
                       match)

W_POS = 1.0 / 20
W_VEL = 1.0 / 160
MIN_H = 1.0   # px: a track whose predicted height is <= this is not reported


def xyxy_to_xyah(b: np.ndarray) -> np.ndarray:
    b = np.asarray(b, np.float64)
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w / h, h])


def xyah_to_xyxy(m: np.ndarray) -> np.ndarray:
    cx, cy, a, h = (float(v) for v in m[:4])
    w = a * h
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class KalmanXYAH:
    def __init__(self) -> None:
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)
        self.H = np.eye(4, 8)

    def initiate(self, xyah: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.concatenate([np.asarray(xyah, np.float64), np.zeros(4)])
        h = mean[3]
        std = np.array([2 * W_POS * h, 2 * W_POS * h, 1e-2, 2 * W_POS * h,
                        10 * W_VEL * h, 10 * W_VEL * h, 1e-5, 10 * W_VEL * h])
        return mean, np.diag(std ** 2)

    def predict(self, mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = mean[3]
        std = np.array([W_POS * h, W_POS * h, 1e-2, W_POS * h,
                        W_VEL * h, W_VEL * h, 1e-5, W_VEL * h])
        return self.F @ mean, self.F @ cov @ self.F.T + np.diag(std ** 2)

    def update(self, mean: np.ndarray, cov: np.ndarray, xyah: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray]:
        h = mean[3]
        r = np.diag(np.array([W_POS * h, W_POS * h, 1e-1, W_POS * h]) ** 2)
        s = self.H @ cov @ self.H.T + r
        k = np.linalg.solve(s, self.H @ cov).T          # P H^T S^-1 (S symmetric)
        mean = mean + k @ (np.asarray(xyah, np.float64) - self.H @ mean)
        cov = cov - k @ s @ k.T
        return mean, (cov + cov.T) / 2


@dataclass
class KTrack:
    tid: int
    mean: np.ndarray
    cov: np.ndarray
    misses: int = 0

    @property
    def box(self) -> np.ndarray:
        return xyah_to_xyxy(self.mean)


class Signal(Protocol):
    def on_frame(self, t: int, frame_path: Path, tracks: list[KTrack]) -> list[float]:
        """Confidence per given track, same order. Called on every frame >= 2."""

    def on_match(self, t: int, frame_path: Path,
                 pairs: list[tuple[KTrack, np.ndarray]]) -> None:
        """After a detector call: (track, detection xyxy) for matched and new tracks."""


def _reportable(tr: KTrack) -> bool:
    if tr.misses != 0 or not np.isfinite(tr.mean[:4]).all():
        return False
    return tr.mean[3] > MIN_H and tr.mean[2] > 0


def run_sequence_kf(frame_files: list[Path], dets: dict, schedule: Schedule,
                    signal: Signal | None = None, timing: dict | None = None):
    """Track one sequence with the Kalman tracker.

    Returns (rows, n_calls), rows as in sdb.track.run_sequence
    (frame, id, x, y, w, h, conf) with conf = 1.0. Per-frame Kalman wall time
    (ms, excluding signal and schedule) is appended to timing["kalman_ms"]."""
    by_frame: dict[int, np.ndarray] = {}
    keep = dets["scores"] >= DET_SCORE
    for f in np.unique(dets["frame"][keep]):
        b = dets["boxes"][keep & (dets["frame"] == f)].astype(np.float64)
        ok = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
        by_frame[int(f)] = b[ok]
    kf = KalmanXYAH()
    tracks: list[KTrack] = []
    next_id = 1
    rows: list[tuple] = []
    n_calls = 0
    since = 0
    size = (0, 0)
    if signal is not None and frame_files:
        img = cv2.imread(str(frame_files[0]))
        if img is None:
            raise IOError(frame_files[0])
        size = (img.shape[1], img.shape[0])
    ms = timing.setdefault("kalman_ms", []) if timing is not None else None
    for t, path in enumerate(frame_files, start=1):
        t0 = time.perf_counter()
        if t >= 2:
            for tr in tracks:
                tr.mean, tr.cov = kf.predict(tr.mean, tr.cov)
        k_time = time.perf_counter() - t0
        rep = [tr for tr in tracks if _reportable(tr)]
        if signal is not None and t >= 2:
            confs = [float(c) for c in signal.on_frame(t, path, rep)]
        else:
            confs = [1.0] * len(rep)
        st = FrameState(
            frame=t, frames_since_call=since, track_confs=confs,
            track_boxes=np.array([tr.box for tr in rep], np.float32).reshape(-1, 4),
            image_size=size, n_frames=len(frame_files))
        pairs: list[tuple[KTrack, np.ndarray]] = []
        if t == 1 or schedule(st):
            n_calls += 1
            since = 0
            t0 = time.perf_counter()
            d = by_frame.get(t, np.zeros((0, 4), np.float64))
            tb = np.array([tr.box for tr in tracks], np.float64).reshape(-1, 4)
            if len(tb) and not np.isfinite(tb).all():
                tb = np.nan_to_num(tb, nan=-1e9, posinf=1e9, neginf=-1e9)
            mp, ut, ud = match(tb, d, IOU_MATCH)
            for i, j in mp:
                tr = tracks[i]
                tr.mean, tr.cov = kf.update(tr.mean, tr.cov, xyxy_to_xyah(d[j]))
                tr.misses = 0
                pairs.append((tr, d[j]))
            for i in ut:
                tracks[i].misses += 1
            tracks = [tr for tr in tracks if tr.misses <= MAX_MISSES]
            for j in ud:
                mean, cov = kf.initiate(xyxy_to_xyah(d[j]))
                tr = KTrack(next_id, mean, cov)
                next_id += 1
                tracks.append(tr)
                pairs.append((tr, d[j]))
            k_time += time.perf_counter() - t0
        else:
            since += 1
        if signal is not None and pairs:
            signal.on_match(t, path, pairs)
        if ms is not None:
            ms.append(k_time * 1000.0)
        for tr in tracks:
            if _reportable(tr):
                x1, y1, x2, y2 = tr.box
                rows.append((t, tr.tid, x1, y1, x2 - x1, y2 - y1, 1.0))
    return rows, n_calls
