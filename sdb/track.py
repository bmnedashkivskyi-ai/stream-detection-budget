"""Cheap tracker between detector calls, plus association at detector calls.

Between detector calls each box is moved by Lucas-Kanade optical flow
(median-flow style): a grid of points inside the box is tracked forward
and backward, points with forward-backward error above FB_MAX are dropped,
and the box moves by the median displacement and scales by the median
ratio of pairwise point distances. Each track carries a confidence equal
to the fraction of its grid points that survived the last flow step.

At a detector call, tracks and detections (score >= det_score, default DET_SCORE) are matched
by IoU with the Hungarian algorithm (IoU >= IOU_MATCH). A matched track
takes the detection box; an unmatched detection starts a new track; a
track unmatched for MAX_MISSES consecutive detector calls is removed.

A schedule decides on which frames the detector is called. Only cached
detections on those frames are visible to the tracker.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import trim_mean

# Fixed before any measurement (Design Note of direction 1 records them).
DET_SCORE = 0.5
IOU_MATCH = 0.3
MAX_MISSES = 2
GRID = 8            # GRID x GRID points per box
FB_MAX = 1.0        # px, at flow resolution
FLOW_SCALE = 0.5    # frames are downscaled by this factor for flow
VEL_MIN_DF = 12     # D12 (OC-107): a velocity needs matched detector boxes >= this many frames apart
MIN_POINTS = 4      # fewer surviving points: the box is not moved
BG_GRID = (24, 14)  # D13: background grid points (x, y) over 3%..97% of the flow-scale frame
BG_MIN_POINTS = 8   # D13: fewer kept background points: no background motion on this frame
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


def _move_box(box: np.ndarray, a: np.ndarray, b: np.ndarray, s: float) -> np.ndarray:
    """The box (full-res) moved by the median displacement of the point pairs a -> b (flow-scale
    px) and scaled by their median pairwise distance ratio clipped to [0.8, 1.25]."""
    x1, y1, x2, y2 = box * s
    w, h = x2 - x1, y2 - y1
    d = np.median(b - a, axis=0)
    i, j = np.triu_indices(len(a), 1)
    da = np.linalg.norm(a[i] - a[j], axis=1)
    db = np.linalg.norm(b[i] - b[j], axis=1)
    valid = da > 1e-3
    scale = float(np.median(db[valid] / da[valid])) if valid.any() else 1.0
    scale = float(np.clip(scale, 0.8, 1.25))
    cx, cy = (x1 + x2) / 2 + d[0], (y1 + y2) / 2 + d[1]
    return np.array([cx - w * scale / 2, cy - h * scale / 2,
                     cx + w * scale / 2, cy + h * scale / 2], np.float32) / s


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
    return _move_box(box, a, b, s), conf, fb


CARRIER_KEYS = ("carrier", "flow_scale", "num_flow_updates", "inner", "scale_est", "agg")


def parse_carrier_config(path: Path) -> tuple[dict, str]:
    """Parse and validate a D8 carrier config JSON; returns (cfg, sha256 of the bytes).

    Keys (all required, unknown keys rejected): carrier "raft", flow_scale 0.5 or 1.0,
    num_flow_updates int >= 1, inner 0 < x <= 1, scale_est bool, agg "median" | "trimmed"."""
    raw = Path(path).read_bytes()
    cfg = json.loads(raw)
    if not isinstance(cfg, dict) or set(cfg) != set(CARRIER_KEYS):
        raise ValueError(f"{path}: keys must be exactly {list(CARRIER_KEYS)}, got "
                         f"{sorted(cfg) if isinstance(cfg, dict) else type(cfg).__name__}")
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
    if cfg["carrier"] != "raft":
        raise ValueError(f"{path}: carrier must be 'raft'")
    if not num(cfg["flow_scale"]) or cfg["flow_scale"] not in (0.5, 1.0):
        raise ValueError(f"{path}: flow_scale must be 0.5 or 1.0")
    u = cfg["num_flow_updates"]
    if not isinstance(u, int) or isinstance(u, bool) or u < 1:
        raise ValueError(f"{path}: num_flow_updates must be an int >= 1")
    if not num(cfg["inner"]) or not 0 < cfg["inner"] <= 1:
        raise ValueError(f"{path}: inner must satisfy 0 < inner <= 1")
    if not isinstance(cfg["scale_est"], bool):
        raise ValueError(f"{path}: scale_est must be a bool")
    if cfg["agg"] not in ("median", "trimmed"):
        raise ValueError(f"{path}: agg must be 'median' or 'trimmed'")
    return cfg, hashlib.sha256(raw).hexdigest()


LIGHT_KEYS = ("carrier", "light_model", "light_score", "snap_iou", "snap")
LIGHT_OPTIONAL_KEYS = ("amb_iou",      # D10: absent means D9 behaviour
                       "consist_scale", "reacq_iou")   # D11: absent means D10 behaviour


def parse_light_config(path: Path) -> tuple[dict, str]:
    """Parse and validate a D9 light-carrier config JSON; returns (cfg, sha256 of the bytes).

    Keys (all required, unknown keys rejected): carrier "light", light_model str (the light
    cache's model name), light_score 0 <= x <= 1, snap_iou 0 < x <= 1, snap "replace" | "blend".
    Optional (D10): amb_iou 0 < x <= 1, the ambiguity veto of snap_boxes; absent = D9 behaviour.
    Optional (D11): consist_scale > 1 and reacq_iou 0 < x < snap_iou, see reacquire_step; absent =
    D10 behaviour."""
    raw = Path(path).read_bytes()
    cfg = json.loads(raw)
    if (not isinstance(cfg, dict) or not set(LIGHT_KEYS) <= set(cfg)
            or set(cfg) - set(LIGHT_KEYS) - set(LIGHT_OPTIONAL_KEYS)):
        raise ValueError(f"{path}: keys must be exactly {list(LIGHT_KEYS)} plus optionally "
                         f"{list(LIGHT_OPTIONAL_KEYS)}, got "
                         f"{sorted(cfg) if isinstance(cfg, dict) else type(cfg).__name__}")
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
    if cfg["carrier"] != "light":
        raise ValueError(f"{path}: carrier must be 'light'")
    if not isinstance(cfg["light_model"], str) or not cfg["light_model"]:
        raise ValueError(f"{path}: light_model must be a non-empty string")
    if not num(cfg["light_score"]) or not 0 <= cfg["light_score"] <= 1:
        raise ValueError(f"{path}: light_score must satisfy 0 <= light_score <= 1")
    if not num(cfg["snap_iou"]) or not 0 < cfg["snap_iou"] <= 1:
        raise ValueError(f"{path}: snap_iou must satisfy 0 < snap_iou <= 1")
    if cfg["snap"] not in ("replace", "blend"):
        raise ValueError(f"{path}: snap must be 'replace' or 'blend'")
    if "amb_iou" in cfg and (not num(cfg["amb_iou"]) or not 0 < cfg["amb_iou"] <= 1):
        raise ValueError(f"{path}: amb_iou must satisfy 0 < amb_iou <= 1")
    if "consist_scale" in cfg and (not num(cfg["consist_scale"]) or not cfg["consist_scale"] > 1):
        raise ValueError(f"{path}: consist_scale must satisfy consist_scale > 1")
    if "reacq_iou" in cfg and (not num(cfg["reacq_iou"])
                               or not 0 < cfg["reacq_iou"] < cfg["snap_iou"]):
        raise ValueError(f"{path}: reacq_iou must satisfy 0 < reacq_iou < snap_iou")
    return cfg, hashlib.sha256(raw).hexdigest()


def snap_boxes(track_boxes: np.ndarray, light_boxes: np.ndarray, snap_iou: float,
               snap: str, amb_iou: float | None = None, stats: dict | None = None,
               detail: dict | None = None) -> np.ndarray:
    """Snap tracks (N,4) onto light-detector boxes (M,4): Hungarian IoU matching, pairs with
    IoU >= snap_iou. A matched track's box becomes the light box ("replace") or the mean of
    the two ("blend"); unmatched tracks are unchanged. Each light box goes to at most one
    track. Returns a new (N,4) float32 array.

    amb_iou (D10; None = D9 behaviour, identical output): a pair (i, j) is vetoed, and track i
    keeps its box, if any other track i' has IoU(i', j) >= amb_iou or any other light box j'
    has IoU(i, j') >= amb_iou. All decisions use the boxes as passed in (before any snap), so
    the order of tracks does not matter. If stats is a dict, stats["pairs"] (Hungarian pairs
    with IoU >= snap_iou) and stats["vetoed"] are incremented. If detail is a dict, the lists
    detail["pairs"], ["vetoed"] and ["snapped"] get those pairs as (track i, light box j) ints;
    vetoed and snapped are disjoint and together make up pairs. Neither changes the output."""
    out = np.array(track_boxes, np.float32).reshape(-1, 4)
    if stats is not None:
        stats.setdefault("pairs", 0)
        stats.setdefault("vetoed", 0)
    if detail is not None:
        for k in ("pairs", "vetoed", "snapped"):
            detail.setdefault(k, [])
    if len(out) == 0 or len(light_boxes) == 0:
        return out
    light_boxes = np.asarray(light_boxes, np.float32)
    pairs, _, _ = match(out, light_boxes, snap_iou)
    iou = iou_matrix(out, light_boxes) if amb_iou is not None else None  # pre-snap state
    for i, j in pairs:
        if stats is not None:
            stats["pairs"] += 1
        if detail is not None:
            detail["pairs"].append((int(i), int(j)))
        if iou is not None and ((np.delete(iou[:, j], i) >= amb_iou).any()
                                or (np.delete(iou[i], j) >= amb_iou).any()):
            if stats is not None:
                stats["vetoed"] += 1
            if detail is not None:
                detail["vetoed"].append((int(i), int(j)))
            continue
        out[i] = light_boxes[j] if snap == "replace" else (out[i] + light_boxes[j]) / 2
        if detail is not None:
            detail["snapped"].append((int(i), int(j)))
    return out


def consistent(b: np.ndarray, p: np.ndarray, s: float) -> bool:
    """D11 consistency check of a light box b against a pre-snap track box p (x1,y1,x2,y2):
    area(b) / area(p) in [1/s^2, s^2] and (w_b/h_b) / (w_p/h_p) in [1/s, s], bounds inclusive.
    A box with a non-positive width or height fails."""
    wb, hb = float(b[2]) - float(b[0]), float(b[3]) - float(b[1])
    wp, hp = float(p[2]) - float(p[0]), float(p[3]) - float(p[1])
    if wb <= 0 or hb <= 0 or wp <= 0 or hp <= 0:
        return False
    area, aspect = (wb * hb) / (wp * hp), (wb / hb) / (wp / hp)
    return 1 / s ** 2 <= area <= s ** 2 and 1 / s <= aspect <= s


def reacquire_step(pre: np.ndarray, out: np.ndarray, light: np.ndarray, detail: dict,
                   consist_scale: float | None, reacq_iou: float | None,
                   stats: dict | None = None) -> np.ndarray:
    """D11 steps after snap_boxes on one frame (OC-095..OC-098). pre (N,4): the track boxes
    before the snap; out (N,4): snap_boxes(pre, light, ..., detail=detail); light (M,4): the
    score-filtered light boxes. With both parameters None, returns out unchanged.

    1. consist_scale (> 1): every snap in detail["snapped"] (i, j) whose light box fails
       consistent(light[j], pre[i], consist_scale) is undone: track i keeps pre[i].
    2. reacq_iou: a track with no Hungarian pair (not in detail["pairs"]) has candidates: light
       boxes not Hungarian-paired at this frame with IoU(pre[i], box) >= reacq_iou that pass the
       consistency check (when consist_scale is set). Track i takes its box (replace) iff it has
       exactly one candidate j and no other track i' has IoU(pre[i'], light[j]) >= reacq_iou.
    Every decision uses pre, so the order of tracks does not matter. stats, if a dict, gets
    "consist_rejected" and "reacq_snapped" increments. Returns a new (N,4) float32 array (or out
    itself when both parameters are None)."""
    if stats is not None:
        stats.setdefault("consist_rejected", 0)
        stats.setdefault("reacq_snapped", 0)
    if consist_scale is None and reacq_iou is None:
        return out
    pre = np.asarray(pre, np.float32).reshape(-1, 4)
    res = np.array(out, np.float32).reshape(-1, 4)
    light = np.asarray(light, np.float32).reshape(-1, 4)
    if consist_scale is not None:
        for i, j in detail.get("snapped", []):
            if not consistent(light[j], pre[i], consist_scale):
                res[i] = pre[i]
                if stats is not None:
                    stats["consist_rejected"] += 1
    if reacq_iou is None or len(pre) == 0 or len(light) == 0:
        return res
    paired_t = {i for i, _ in detail.get("pairs", [])}
    paired_l = {j for _, j in detail.get("pairs", [])}
    iou = iou_matrix(pre, light)
    hit = iou >= reacq_iou
    for i in range(len(pre)):
        if i in paired_t:
            continue
        cands = [j for j in np.flatnonzero(hit[i]) if j not in paired_l
                 and (consist_scale is None or consistent(light[j], pre[i], consist_scale))]
        if len(cands) != 1:
            continue
        j = cands[0]
        if hit[:, j].sum() != 1:     # the box overlaps another track at reacq_iou
            continue
        res[i] = light[j]
        if stats is not None:
            stats["reacq_snapped"] += 1
    return res


def _sample_flow(flow: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Bilinear samples of flow (2, H, W) at pts (N, 2) as (x, y) pixel-index coordinates,
    coordinates clamped to the map (border clamp). Returns (N, 2)."""
    _, H, W = flow.shape
    x = np.clip(pts[:, 0], 0, W - 1)
    y = np.clip(pts[:, 1], 0, H - 1)
    x0 = np.minimum(np.floor(x).astype(int), W - 2) if W > 1 else np.zeros(len(x), int)
    y0 = np.minimum(np.floor(y).astype(int), H - 2) if H > 1 else np.zeros(len(y), int)
    x1, y1 = np.minimum(x0 + 1, W - 1), np.minimum(y0 + 1, H - 1)
    ax, ay = (x - x0)[:, None], (y - y0)[:, None]
    f = lambda yy, xx: flow[:, yy, xx].T.astype(np.float64)  # noqa: E731
    return ((1 - ay) * ((1 - ax) * f(y0, x0) + ax * f(y0, x1))
            + ay * ((1 - ax) * f(y1, x0) + ax * f(y1, x1)))


def flow_box_dense(flow_t: np.ndarray, box: np.ndarray, s: float, inner: float,
                   scale_est: bool, agg: str) -> tuple[np.ndarray, float, np.ndarray]:
    """Move one box (full-res coords) by a dense flow map flow_t (2, H, W) at scale s.

    GRID x GRID points on the inner `inner` fraction of the box (at scale s); the flow is
    sampled bilinearly (border clamp); displacement = median ("median") or 20%-trimmed
    mean ("trimmed") of the samples; scale = median pairwise-distance ratio clipped to
    [0.8, 1.25] if scale_est else 1.0. Boxes under 2 px at scale s stay put.
    Returns (box, 1.0, empty array)."""
    x1, y1, x2, y2 = (box * s).astype(np.float64)
    w, h = x2 - x1, y2 - y1
    empty = np.zeros(0, np.float32)
    if w < 2 or h < 2:
        return box.copy(), 1.0, empty
    m = (1 - inner) / 2
    gx = np.linspace(x1 + m * w, x2 - m * w, GRID)
    gy = np.linspace(y1 + m * h, y2 - m * h, GRID)
    a = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
    d_all = _sample_flow(flow_t, a)
    d = np.median(d_all, axis=0) if agg == "median" else trim_mean(d_all, 0.2, axis=0)
    scale = 1.0
    if scale_est:
        b = a + d_all
        i, j = np.triu_indices(len(a), 1)
        da = np.linalg.norm(a[i] - a[j], axis=1)
        db = np.linalg.norm(b[i] - b[j], axis=1)
        valid = da > 1e-3
        if valid.any():
            scale = float(np.clip(np.median(db[valid] / da[valid]), 0.8, 1.25))
    cx, cy = (x1 + x2) / 2 + d[0], (y1 + y2) / 2 + d[1]
    nb = np.array([cx - w * scale / 2, cy - h * scale / 2,
                   cx + w * scale / 2, cy + h * scale / 2]) / s
    return nb.astype(np.float32), 1.0, empty


LKV_KEYS = ("carrier", "vel_conf", "vel_weight")


def parse_lkv_config(path: Path) -> tuple[dict, str]:
    """Parse and validate a D12 lkv carrier config JSON; returns (cfg, sha256 of the bytes).

    Keys (all required, unknown keys rejected): carrier "lkv", vel_conf 0 < x <= 1,
    vel_weight 0 < x <= 1."""
    raw = Path(path).read_bytes()
    cfg = json.loads(raw)
    if not isinstance(cfg, dict) or set(cfg) != set(LKV_KEYS):
        raise ValueError(f"{path}: keys must be exactly {list(LKV_KEYS)}, got "
                         f"{sorted(cfg) if isinstance(cfg, dict) else type(cfg).__name__}")
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
    if cfg["carrier"] != "lkv":
        raise ValueError(f"{path}: carrier must be 'lkv'")
    for k in ("vel_conf", "vel_weight"):
        if not num(cfg[k]) or not 0 < cfg[k] <= 1:
            raise ValueError(f"{path}: {k} must satisfy 0 < {k} <= 1")
    return cfg, hashlib.sha256(raw).hexdigest()


def velocity_step(lk_box: np.ndarray, old_box: np.ndarray, conf: float,
                  vel: np.ndarray | None, vel_conf: float, vel_weight: float
                  ) -> tuple[np.ndarray, bool]:
    """D12 lkv step on one track: lk_box is flow_box's output for old_box, conf its confidence,
    vel the track's detector-box velocity (px per frame) or None. If conf < vel_conf (strict) and
    vel is not None, the new centre is centre(old) + vel_weight * vel + (1 - vel_weight) * d_LK
    with d_LK = centre(lk) - centre(old), and the size is the LK box's. Returns (box, blended);
    otherwise (lk_box, False)."""
    if vel is None or not conf < vel_conf:
        return lk_box, False
    lk = np.asarray(lk_box, np.float64)
    old = np.asarray(old_box, np.float64)
    c_old = (old[:2] + old[2:]) / 2
    d_lk = (lk[:2] + lk[2:]) / 2 - c_old
    c_new = c_old + vel_weight * np.asarray(vel, np.float64) + (1 - vel_weight) * d_lk
    half = (lk[2:] - lk[:2]) / 2
    return np.concatenate([c_new - half, c_new + half]).astype(np.float32), True


LKB_KEYS = ("carrier", "bg_tol", "fg_min")


def parse_lkb_config(path: Path) -> tuple[dict, str]:
    """Parse and validate a D13 lkb carrier config JSON; returns (cfg, sha256 of the bytes).

    Keys (all required, unknown keys rejected): carrier "lkb", bg_tol > 0 and finite (px per frame
    at flow scale), fg_min 0 < x <= 1. Bools are rejected."""
    raw = Path(path).read_bytes()
    cfg = json.loads(raw)
    if not isinstance(cfg, dict) or set(cfg) != set(LKB_KEYS):
        raise ValueError(f"{path}: keys must be exactly {list(LKB_KEYS)}, got "
                         f"{sorted(cfg) if isinstance(cfg, dict) else type(cfg).__name__}")
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
    if cfg["carrier"] != "lkb":
        raise ValueError(f"{path}: carrier must be 'lkb'")
    if not num(cfg["bg_tol"]) or not np.isfinite(cfg["bg_tol"]) or not cfg["bg_tol"] > 0:
        raise ValueError(f"{path}: bg_tol must be a finite number > 0")
    if not num(cfg["fg_min"]) or not 0 < cfg["fg_min"] <= 1:
        raise ValueError(f"{path}: fg_min must satisfy 0 < fg_min <= 1")
    return cfg, hashlib.sha256(raw).hexdigest()


LIGHTB_KEYS = ("carrier", "light_model", "light_score", "snap_iou", "snap", "amb_iou", "bg_tol",
               "fg_min")


def parse_lightb_config(path: Path) -> tuple[dict, str]:
    """Parse and validate a D15 lightb carrier config JSON; returns (cfg, sha256 of the bytes).

    Keys (all required, unknown keys rejected; D11's consist_scale / reacq_iou are not accepted):
    carrier "lightb"; the D10 keys with parse_light_config's checks (light_model non-empty str,
    0 <= light_score <= 1, 0 < snap_iou <= 1, snap "replace" | "blend", 0 < amb_iou <= 1); and
    parse_lkb_config's bg_tol > 0 and finite, 0 < fg_min <= 1. Bools are rejected."""
    raw = Path(path).read_bytes()
    cfg = json.loads(raw)
    if not isinstance(cfg, dict) or set(cfg) != set(LIGHTB_KEYS):
        raise ValueError(f"{path}: keys must be exactly {list(LIGHTB_KEYS)}, got "
                         f"{sorted(cfg) if isinstance(cfg, dict) else type(cfg).__name__}")
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
    if cfg["carrier"] != "lightb":
        raise ValueError(f"{path}: carrier must be 'lightb'")
    if not isinstance(cfg["light_model"], str) or not cfg["light_model"]:
        raise ValueError(f"{path}: light_model must be a non-empty string")
    if not num(cfg["light_score"]) or not 0 <= cfg["light_score"] <= 1:
        raise ValueError(f"{path}: light_score must satisfy 0 <= light_score <= 1")
    if not num(cfg["snap_iou"]) or not 0 < cfg["snap_iou"] <= 1:
        raise ValueError(f"{path}: snap_iou must satisfy 0 < snap_iou <= 1")
    if cfg["snap"] not in ("replace", "blend"):
        raise ValueError(f"{path}: snap must be 'replace' or 'blend'")
    if not num(cfg["amb_iou"]) or not 0 < cfg["amb_iou"] <= 1:
        raise ValueError(f"{path}: amb_iou must satisfy 0 < amb_iou <= 1")
    if not num(cfg["bg_tol"]) or not np.isfinite(cfg["bg_tol"]) or not cfg["bg_tol"] > 0:
        raise ValueError(f"{path}: bg_tol must be a finite number > 0")
    if not num(cfg["fg_min"]) or not 0 < cfg["fg_min"] <= 1:
        raise ValueError(f"{path}: fg_min must satisfy 0 < fg_min <= 1")
    return cfg, hashlib.sha256(raw).hexdigest()


LIGHTS_KEYS = ("carrier", "light_model", "light_score", "snap_iou", "snap", "amb_iou", "light_at")


def parse_lights_config(path: Path) -> tuple[dict, str]:
    """Parse and validate a D18 lights carrier config JSON; returns (cfg, sha256 of the bytes).

    Keys (all required, unknown keys rejected; D11's consist_scale / reacq_iou are not accepted):
    carrier "lights"; the D10 keys with parse_light_config's checks (light_model non-empty str,
    0 <= light_score <= 1, 0 < snap_iou <= 1, snap "replace" | "blend", 0 < amb_iou <= 1); and
    light_at, a non-empty strictly increasing list of ints in 1..11 (the frames since the last
    detector call on which the snap runs). Bools are rejected."""
    raw = Path(path).read_bytes()
    cfg = json.loads(raw)
    if not isinstance(cfg, dict) or set(cfg) != set(LIGHTS_KEYS):
        raise ValueError(f"{path}: keys must be exactly {list(LIGHTS_KEYS)}, got "
                         f"{sorted(cfg) if isinstance(cfg, dict) else type(cfg).__name__}")
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
    if cfg["carrier"] != "lights":
        raise ValueError(f"{path}: carrier must be 'lights'")
    if not isinstance(cfg["light_model"], str) or not cfg["light_model"]:
        raise ValueError(f"{path}: light_model must be a non-empty string")
    if not num(cfg["light_score"]) or not 0 <= cfg["light_score"] <= 1:
        raise ValueError(f"{path}: light_score must satisfy 0 <= light_score <= 1")
    if not num(cfg["snap_iou"]) or not 0 < cfg["snap_iou"] <= 1:
        raise ValueError(f"{path}: snap_iou must satisfy 0 < snap_iou <= 1")
    if cfg["snap"] not in ("replace", "blend"):
        raise ValueError(f"{path}: snap must be 'replace' or 'blend'")
    if not num(cfg["amb_iou"]) or not 0 < cfg["amb_iou"] <= 1:
        raise ValueError(f"{path}: amb_iou must satisfy 0 < amb_iou <= 1")
    la = cfg["light_at"]
    if (not isinstance(la, list) or not la
            or not all(isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 11 for v in la)
            or any(a >= b for a, b in zip(la, la[1:]))):
        raise ValueError(f"{path}: light_at must be a non-empty strictly increasing list of ints "
                         f"in 1..11")
    return cfg, hashlib.sha256(raw).hexdigest()


SOT_KEYS = ("carrier", "model", "min_score")
SOT_MIN_SIDE = 2   # OC-132: smallest taken / init box side, px (TrackerVit.init raises on 1x1 edge boxes)
# D16 (OC-121): model files at fixed paths with pinned sha256 (Design Note Grounding)
SOT_MODEL_DIR = Path(__file__).resolve().parents[1] / "data/models/sot"
SOT_MODELS = {
    "vit": {"vittrack_2023sep.onnx":
            "2990f0b7cd44d92afa48cd97db6de7be113fc1d9594fddb74e2725c10478e91d"},
    "nano": {"nanotrack_backbone_sim.onnx":
             "530bdd0cd00f19afab79a863e71ba71e3312395a5dc9151af675082bdaaa2fc4",
             "nanotrack_head_sim.onnx":
             "0d8c0637be849f092cc7236cae02e55c8b9455ebe37ba50601d6115db4247cd9"},
}


def sot_model_sha256(model: str) -> dict[str, str]:
    """D16: {file name: sha256} of the model's files in SOT_MODEL_DIR; ValueError unless every
    file's sha256 equals its pinned value (OSError if a file is missing)."""
    if model not in SOT_MODELS:
        raise ValueError(f"unknown sot model {model!r}")
    got = {}
    for name, want in SOT_MODELS[model].items():
        sha = hashlib.sha256((SOT_MODEL_DIR / name).read_bytes()).hexdigest()
        if sha != want:
            raise ValueError(f"{SOT_MODEL_DIR / name}: sha256 {sha} != pinned {want}")
        got[name] = sha
    return got


def parse_sot_config(path: Path) -> tuple[dict, str]:
    """Parse and validate a D16 sot carrier config JSON; returns (cfg, sha256 of the bytes).

    Keys (all required, unknown keys rejected): carrier "sot", model "vit" | "nano", min_score a
    number with 0 <= min_score < 1 (bools rejected). The model's files must match their pinned
    sha256 (sot_model_sha256)."""
    raw = Path(path).read_bytes()
    cfg = json.loads(raw)
    if not isinstance(cfg, dict) or set(cfg) != set(SOT_KEYS):
        raise ValueError(f"{path}: keys must be exactly {list(SOT_KEYS)}, got "
                         f"{sorted(cfg) if isinstance(cfg, dict) else type(cfg).__name__}")
    if cfg["carrier"] != "sot":
        raise ValueError(f"{path}: carrier must be 'sot'")
    if cfg["model"] not in ("vit", "nano"):
        raise ValueError(f"{path}: model must be 'vit' or 'nano'")
    ms = cfg["min_score"]
    if not isinstance(ms, (int, float)) or isinstance(ms, bool) or not 0 <= ms < 1:
        raise ValueError(f"{path}: min_score must be a number with 0 <= min_score < 1")
    sot_model_sha256(cfg["model"])
    return cfg, hashlib.sha256(raw).hexdigest()


SOTG_KEYS = ("carrier", "model", "min_score", "amb_iou")


def parse_sotg_config(path: Path) -> tuple[dict, str]:
    """Parse and validate a D17 sotg carrier config JSON; returns (cfg, sha256 of the bytes).

    Keys (all required, unknown keys rejected): carrier "sotg", model and min_score as
    parse_sot_config (model files checked against their pinned sha256), amb_iou a float with
    0 < amb_iou < 1 (ints and bools rejected) (OC-136)."""
    raw = Path(path).read_bytes()
    cfg = json.loads(raw)
    if not isinstance(cfg, dict) or set(cfg) != set(SOTG_KEYS):
        raise ValueError(f"{path}: keys must be exactly {list(SOTG_KEYS)}, got "
                         f"{sorted(cfg) if isinstance(cfg, dict) else type(cfg).__name__}")
    if cfg["carrier"] != "sotg":
        raise ValueError(f"{path}: carrier must be 'sotg'")
    if cfg["model"] not in ("vit", "nano"):
        raise ValueError(f"{path}: model must be 'vit' or 'nano'")
    ms = cfg["min_score"]
    if not isinstance(ms, (int, float)) or isinstance(ms, bool) or not 0 <= ms < 1:
        raise ValueError(f"{path}: min_score must be a number with 0 <= min_score < 1")
    amb = cfg["amb_iou"]
    if not isinstance(amb, float) or not 0 < amb < 1:
        raise ValueError(f"{path}: amb_iou must be a float with 0 < amb_iou < 1")
    sot_model_sha256(cfg["model"])
    return cfg, hashlib.sha256(raw).hexdigest()


def sot_xywh(box: np.ndarray, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """D16: an (x1, y1, x2, y2) box as OpenCV's integer (x, y, w, h) for init: corners rounded half
    up, clipped to the (width, height) image, w and h at least SOT_MIN_SIDE (OC-132)."""
    W, H = size
    m = SOT_MIN_SIDE
    x1, y1, x2, y2 = (int(np.floor(float(v) + 0.5)) for v in box)
    x = min(max(x1, 0), W - m)
    y = min(max(y1, 0), H - m)
    x2 = min(max(x2, x + m), W)
    y2 = min(max(y2, y + m), H)
    return x, y, x2 - x, y2 - y


def _sot_tracker(model: str):
    """D16: a fresh OpenCV tracker; DNN backend OpenCV, target CPU (OC-127)."""
    if model == "vit":
        p = cv2.TrackerVit_Params()
        p.net = str(SOT_MODEL_DIR / "vittrack_2023sep.onnx")
        make = cv2.TrackerVit.create
    else:
        p = cv2.TrackerNano_Params()
        p.backbone = str(SOT_MODEL_DIR / "nanotrack_backbone_sim.onnx")
        p.neckhead = str(SOT_MODEL_DIR / "nanotrack_head_sim.onnx")
        make = cv2.TrackerNano.create
    p.backend = cv2.dnn.DNN_BACKEND_OPENCV
    p.target = cv2.dnn.DNN_TARGET_CPU
    return make(p)


def background_motion(prev: np.ndarray, cur: np.ndarray, boxes: np.ndarray,
                      s: float = FLOW_SCALE) -> np.ndarray | None:
    """D13: median forward-backward-checked LK displacement (flow-scale px, shape (2,)) of a frame
    grid outside all boxes (N,4 full-res; boundary inclusive), or None with fewer than
    BG_MIN_POINTS kept points. prev and cur are gray frames at scale s."""
    h, w = prev.shape[:2]
    gx = np.linspace(0.03 * w, 0.97 * w, BG_GRID[0])
    gy = np.linspace(0.03 * h, 0.97 * h, BG_GRID[1])
    pts = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
    inside = np.zeros(len(pts), bool)
    for x1, y1, x2, y2 in np.asarray(boxes, np.float64).reshape(-1, 4) * s:
        inside |= (pts[:, 0] >= x1) & (pts[:, 0] <= x2) & (pts[:, 1] >= y1) & (pts[:, 1] <= y2)
    p0 = pts[~inside].reshape(-1, 1, 2).astype(np.float32)
    if len(p0) < BG_MIN_POINTS:
        return None
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, **LK_PARAMS)
    p0b, st2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **LK_PARAMS)
    fb = np.linalg.norm((p0 - p0b).reshape(-1, 2), axis=1)
    ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < FB_MAX)
    if ok.sum() < BG_MIN_POINTS:
        return None
    return np.median((p1 - p0).reshape(-1, 2)[ok], axis=0)


def masked_flow_box(prev: np.ndarray, cur: np.ndarray, box: np.ndarray, bg: np.ndarray | None,
                    bg_tol: float, fg_min: float, s: float = FLOW_SCALE
                    ) -> tuple[np.ndarray, float, np.ndarray, bool, bool]:
    """D13: flow_box with the background points dropped. The grid, forward-backward check and
    confidence are flow_box's. Among the kept points, fg = those with |d - bg| > bg_tol (strict,
    Euclidean, flow-scale px). If bg is not None and len(fg) >= max(MIN_POINTS, fg_min * len(kept)):
    the centre moves by the median displacement of fg and the scale is the median pairwise
    distance ratio over fg clipped to [0.8, 1.25]; returns (box, conf, fb, True, dropped) with dropped =
    len(fg) < len(kept) (at least one kept point was dropped as background; if not, the box equals
    flow_box's). Otherwise flow_box's own output, False, False."""
    x1, y1, x2, y2 = box * s
    w, h = x2 - x1, y2 - y1
    if w < 2 or h < 2:
        return box.copy(), 0.0, np.full(GRID * GRID, np.inf, np.float32), False, False
    gx = np.linspace(x1 + 0.1 * w, x2 - 0.1 * w, GRID)
    gy = np.linspace(y1 + 0.1 * h, y2 - 0.1 * h, GRID)
    p0 = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 1, 2).astype(np.float32)
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, **LK_PARAMS)
    p0b, st2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **LK_PARAMS)
    fb = np.linalg.norm((p0 - p0b).reshape(-1, 2), axis=1).astype(np.float32)
    ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < FB_MAX)
    conf = float(ok.mean())
    if ok.sum() < MIN_POINTS:
        return box.copy(), conf, fb, False, False
    a, b = p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok]
    if bg is not None:
        fg = np.linalg.norm((b - a) - np.asarray(bg, np.float64), axis=1) > bg_tol
        if int(fg.sum()) >= max(MIN_POINTS, fg_min * len(a)):
            return _move_box(box, a[fg], b[fg], s), conf, fb, True, int(fg.sum()) < len(a)
    return _move_box(box, a, b, s), conf, fb, False, False


@dataclass
class Track:
    tid: int
    box: np.ndarray
    conf: float = 1.0
    misses: int = 0
    fb: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    # D12: (frame, centre) of the last two matched detector boxes (births included)
    det_hist: list = field(default_factory=list)

    def note_det(self, frame: int, box: np.ndarray) -> None:
        b = np.asarray(box, np.float64)
        self.det_hist = (self.det_hist + [(frame, (b[:2] + b[2:]) / 2)])[-2:]

    def velocity(self) -> np.ndarray | None:
        """Centre velocity (full-res px per frame) between the last two matched detector boxes,
        or None with fewer than two or less than VEL_MIN_DF frames apart."""
        if len(self.det_hist) < 2:
            return None
        (f0, c0), (f1, c1) = self.det_hist
        if f1 - f0 < VEL_MIN_DF:
            return None
        return (c1 - c0) / (f1 - f0)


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
                 signal=None, timing: dict | None = None, carrier: str = "lk",
                 flow=None, carrier_cfg: dict | None = None, light_dets: dict | None = None,
                 snap_hook=None, det_score: float = DET_SCORE):
    """Track one sequence. dets: npz-like with boxes, scores, frame.

    Returns (rows, n_calls) where rows are MOT rows
    (frame, id, x, y, w, h, conf).

    signal (optional) only supplies the confidences the schedule sees; it never
    changes boxes, IDs or association, and rows keep the point-survival conf.
    Frame t >= 2: flow step, then confs = signal.on_frame(t, path, reported
    tracks); after a detector call, signal.on_match(t, path, pairs) with
    (track, detection box) for each matched and each new track (skipped when
    there are none). With signal=None the output is that of the signal-free
    tracker. timing["flow_ms"] gets, per frame, the time from after the frame load to the end of
    the flow work: "lk"/"lkv"/"lkb" the LK or masked steps (lkb incl. background_motion), "raft" the
    dense flow boxes, "light" the LK step only, "lightb" the lkb step only (not the light snap),
    "sot"/"sotg" the tracker updates and failed-update re-inits (sotg adds its LK fallback; not
    re-inits after a detector call). About 0 on frame 1. It never enters rows. Because the timed
    work differs, flow_ms values are not comparable across carriers as a cost.

    carrier "lk" (default): the LK step above. carrier "raft": no LK; flow is a cached
    array (n_frames - 1, 2, H, W) (index t - 2 = flow into frame t) at carrier_cfg's
    flow_scale, boxes move by flow_box_dense with carrier_cfg's inner/scale_est/agg and
    track confidence stays 1.0. A cache of the wrong length raises ValueError before
    any frame is processed.

    carrier "light": the LK step, then on frames t >= 2 that are not detector calls the boxes
    of light_dets (cache dict like dets, frame count must equal len(frame_files)) with score >=
    carrier_cfg["light_score"] are matched to all tracks (misses included) and snapped by
    snap_boxes (carrier_cfg's snap_iou, snap, optional amb_iou veto), then reacquire_step
    (optional D11 consist_scale / reacq_iou; absent = D10 output). With timing a dict,
    timing["snap_pairs"] / ["snap_vetoed"] / ["consist_rejected"] / ["reacq_snapped"]
    accumulate the Hungarian pairs, vetoed pairs, snaps undone by the consistency check and
    re-acquired tracks.
    Light boxes never start, end or revive
    tracks, and are not used at call frames.

    carrier "lkv" (D12): per track on every frame t >= 2 (before association), the LK step, then
    velocity_step with carrier_cfg's vel_conf / vel_weight and the track's detector-box
    velocity. With timing a dict, timing["lk_steps"] counts the track LK steps and
    timing["vel_steps"] those where the velocity was blended in. Track conf stays the LK conf.

    carrier "lkb" (D13): per frame t >= 2 with tracks, background_motion from all track boxes (misses
    included, before this frame's step), then masked_flow_box per track with carrier_cfg's bg_tol /
    fg_min. With timing a dict, timing["lk_steps"] counts the track steps, ["bg_frames"] the frames
    where bg exists and ["masked_steps"] the steps that took the foreground rule, ["dropped_steps"] those of them
    where at least one kept point was dropped as background (all start at 0).

    carrier "lights" (D18, OC-141, OC-142): exactly "light" (carrier_cfg a parse_lights_config dict;
    light_dets as for "light") except that the snap runs only on non-call frames t >= 2 whose
    `since` (frames since the last call, 1 on the frame after a call) is in carrier_cfg["light_at"];
    on the other non-call frames only the LK step. With a timing dict, timing["light_frames"]
    counts the non-call frames t >= 2 the snap is due on (any `since` for "light"), whether or not
    tracks or light boxes exist; with light_at = [1..11] the output is that of "light".

    carrier "lightb" (D15, OC-115): on every frame t >= 2 exactly the "lkb" step above (carrier_cfg's
    bg_tol / fg_min, its timing counters), then on non-call frames exactly the "light" snap above
    (carrier_cfg's light_score, snap_iou, snap, amb_iou; light_dets as for "light"; its timing
    counters). carrier_cfg is a parse_lightb_config dict; with fg_min > 1 (a dict passed directly,
    the parser rejects it) the mask is never taken and the output is that of "light".

    snap_hook (carrier "light" only; Goal 07 dir 2 diagnostics; None = the output above,
    unchanged): on every non-call frame t >= 2 with tracks (frames without light boxes too) it
    is called as snap_hook(t, tids, reported, pre, light_all, light_scores, out, detail) with
    all tracks (reported = misses == 0), pre (N,4) the boxes after the LK step, light_all (M,4)
    and light_scores (M,) every light box of frame t unfiltered, and out (N,4) and detail the
    snap_boxes + reacquire_step result and snap_boxes' detail lists, indexed into the
    score-filtered light boxes;
    detail["light_idx"] maps those indices to rows of light_all. On frames without a filtered
    light box out equals pre and the lists are empty. The returned (N,4) boxes replace the
    track boxes.

    carrier "sot" (D16, OC-120, OC-129): no LK; frames are read once as full-resolution BGR.
    Each track owns one OpenCV tracker (carrier_cfg's model, a parse_sot_config dict; the model
    files' sha256 are checked again before the first frame). At a call every matched and every
    new track gets a fresh tracker initialised on the frame with its detection box; unmatched
    tracks keep theirs. On every frame t >= 2, before the schedule, every track (misses
    included) updates; the box (x1, y1, x2, y2, float32) is taken if the update succeeds and the
    tracking score is >= carrier_cfg["min_score"], and conf becomes the score; otherwise (ok
    False, a returned box with w or h < 2, a cv2.error raised by update (OC-131, OC-132), or a
    score below min_score) box and conf stay and a fresh tracker is initialised on the kept box on
    the same frame (the init box is the kept box rounded and clipped by sot_xywh, at least 2 x 2
    inside the image; the reported box is the kept box). If an init raises cv2.error the track
    keeps its box with no tracker (OC-132): on each following frame it does not move (a failed
    update) and init is tried again on its kept box; a matched call inits on the detection box.
    With timing a dict, timing["sot_updates"] counts the update steps (trackerless tracks
    included), ["sot_kept"] those whose box was not taken, ["sot_inits"] the successful inits
    (calls and re-inits) and ["sot_init_failed"] the inits that raised (all start at 0). Every
    kept update and every matched or new track at a call attempts one init, so sot_inits +
    sot_init_failed = sot_kept + (matched + new tracks over all calls); a track whose update fails
    on a call frame and is then matched is initialised twice on that frame.

    carrier "sotg" (D17, OC-135, OC-136): exactly the "sot" step above (carrier_cfg a
    parse_sotg_config dict), then on every frame t >= 2 one ambiguity pass over all tracks (misses
    included), computed once from the boxes after this frame's updates: a track whose box has IoU
    >= carrier_cfg["amb_iou"] with any other track's box is ambiguous (both of a pair). An
    ambiguous track's box and conf become flow_box (the "lk" step, grey frames at FLOW_SCALE) from
    its box at the start of the frame, and its tracker is re-initialised on that box (OC-132
    failure handling applies; a track whose update failed is thus initialised twice). Frames are
    read once as BGR and once as grey; image_size comes from the BGR frame. With timing a dict,
    the "sot" counters plus timing["sotg_ambiguous"] (ambiguous track updates; starts at 0). With
    amb_iou > 1 (a dict passed directly; the parser rejects it) the output is that of "sot"."""
    dense = carrier == "raft"
    if carrier not in ("lk", "raft", "light", "lights", "lkv", "lkb", "lightb", "sot", "sotg"):
        raise ValueError(f"unknown carrier {carrier!r}")
    sotg = carrier == "sotg"
    sot = carrier in ("sot", "sotg")
    sots: dict = {}   # sot: track id -> its OpenCV tracker
    if sot:
        if carrier_cfg is None:
            raise ValueError(f"carrier {carrier} needs carrier_cfg")
        sot_model_sha256(carrier_cfg["model"])
    if carrier == "lkv" and carrier_cfg is None:
        raise ValueError("carrier lkv needs carrier_cfg")
    if carrier == "lkb" and carrier_cfg is None:
        raise ValueError("carrier lkb needs carrier_cfg")
    if snap_hook is not None and carrier != "light":
        raise ValueError("snap_hook needs carrier 'light'")
    light_by_frame: dict[int, np.ndarray] = {}
    light_all_by_frame: dict[int, tuple] = {}   # snap_hook only: unfiltered boxes, scores, idx
    if carrier in ("light", "lights", "lightb"):
        if light_dets is None or carrier_cfg is None:
            raise ValueError(f"carrier {carrier} needs light_dets and carrier_cfg")
        if int(light_dets["n_frames"]) != len(frame_files):
            raise ValueError(f"light cache has {int(light_dets['n_frames'])} frames, sequence has "
                             f"{len(frame_files)}")
        lk_keep = light_dets["scores"] >= carrier_cfg["light_score"]
        for f in np.unique(light_dets["frame"][lk_keep]):
            light_by_frame[int(f)] = light_dets["boxes"][lk_keep & (light_dets["frame"] == f)]
        if snap_hook is not None:
            for f in np.unique(light_dets["frame"]):
                m = light_dets["frame"] == f
                light_all_by_frame[int(f)] = (np.asarray(light_dets["boxes"][m], np.float32),
                                              np.asarray(light_dets["scores"][m], np.float32),
                                              np.flatnonzero(lk_keep[m]))
    if dense:
        if flow is None or carrier_cfg is None:
            raise ValueError("carrier raft needs flow and carrier_cfg")
        if flow.ndim != 4 or flow.shape[0] != len(frame_files) - 1 or flow.shape[1] != 2:
            raise ValueError(f"flow cache shape {tuple(flow.shape)} does not match "
                             f"{len(frame_files)} frames (want ({len(frame_files) - 1}, 2, H, W))")
        img0 = cv2.imread(str(frame_files[0]), cv2.IMREAD_GRAYSCALE)
        if img0 is None:
            raise IOError(frame_files[0])
        size = (img0.shape[1], img0.shape[0])
        fs = carrier_cfg["flow_scale"]
    by_frame: dict[int, np.ndarray] = {}
    keep = dets["scores"] >= det_score  # D23: DET_SCORE unless given
    for f in np.unique(dets["frame"][keep]):
        by_frame[int(f)] = dets["boxes"][keep & (dets["frame"] == f)]
    tracks: list[Track] = []
    next_id = 1
    rows = []
    n_calls = 0
    since = 0
    prev = None
    flow_ms = timing.setdefault("flow_ms", []) if timing is not None else None
    if carrier in ("lkb", "lightb") and timing is not None:
        for k in ("lk_steps", "bg_frames", "masked_steps", "dropped_steps"):
            timing.setdefault(k, 0)
    if carrier in ("light", "lights") and timing is not None:
        timing.setdefault("light_frames", 0)
    light_at = set(carrier_cfg["light_at"]) if carrier == "lights" else None
    if sot and timing is not None:
        for k in ("sot_updates", "sot_kept", "sot_inits", "sot_init_failed"):
            timing.setdefault(k, 0)
    if sotg and timing is not None:
        timing.setdefault("sotg_ambiguous", 0)

    def sot_init(tr: Track, img: np.ndarray) -> None:
        """Fresh tracker on tr.box; if init raises cv2.error the track has no tracker (OC-132)."""
        sots.pop(tr.tid, None)
        trk = _sot_tracker(carrier_cfg["model"])
        try:
            trk.init(img, sot_xywh(tr.box, size))
        except cv2.error:
            if timing is not None:
                timing["sot_init_failed"] += 1
            return
        sots[tr.tid] = trk
        if timing is not None:
            timing["sot_inits"] += 1
    for t, path in enumerate(frame_files, start=1):
        if dense:
            cur = None
        elif sot:
            cur = load_gray_sized(path)[0] if sotg else None   # sotg: grey for the LK fallback
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise IOError(path)
            size = (bgr.shape[1], bgr.shape[0])
        else:
            cur, size = load_gray_sized(path)
        t0 = time.perf_counter()
        if dense:
            if t >= 2 and tracks:
                ft = np.asarray(flow[t - 2], np.float32)
                for tr in tracks:
                    tr.box, tr.conf, tr.fb = flow_box_dense(
                        ft, tr.box, fs, carrier_cfg["inner"], carrier_cfg["scale_est"],
                        carrier_cfg["agg"])
        elif sot:
            if t >= 2:
                before = [tr.box for tr in tracks]   # sotg: boxes at the start of the frame
                for tr in tracks:
                    # OC-131, OC-132: no tracker, ok False, w or h < 2 or a raised update fails
                    taken = False
                    if tr.tid in sots:
                        try:
                            ok, (x, y, w, h) = sots[tr.tid].update(bgr)
                            score = float(sots[tr.tid].getTrackingScore())
                            taken = (bool(ok) and w >= SOT_MIN_SIDE and h >= SOT_MIN_SIDE
                                     and score >= carrier_cfg["min_score"])
                        except cv2.error:
                            pass
                    if timing is not None:
                        timing["sot_updates"] += 1
                        timing["sot_kept"] += int(not taken)
                    if taken:
                        tr.box = np.array([x, y, x + w, y + h], np.float32)
                        tr.conf = score
                    else:   # OC-129: box stays, tracker re-anchored on it (or init retried)
                        sot_init(tr, bgr)
                if sotg and len(tracks) > 1:   # OC-135: one pass over the post-update boxes
                    boxes = np.array([tr.box for tr in tracks], np.float32)
                    iou = iou_matrix(boxes, boxes)
                    np.fill_diagonal(iou, 0.0)
                    amb = (iou >= carrier_cfg["amb_iou"]).any(axis=1)
                    for tr, old, a in zip(tracks, before, amb):
                        if a:
                            tr.box, tr.conf, _ = flow_box(prev, cur, old)
                            sot_init(tr, bgr)
                            if timing is not None:
                                timing["sotg_ambiguous"] += 1
        elif prev is not None and carrier in ("lkb", "lightb"):
            if tracks:
                bg = background_motion(prev, cur, np.array([tr.box for tr in tracks], np.float32))
                if timing is not None:
                    timing["bg_frames"] += int(bg is not None)
                for tr in tracks:
                    tr.box, tr.conf, tr.fb, masked, dropped = masked_flow_box(
                        prev, cur, tr.box, bg, carrier_cfg["bg_tol"], carrier_cfg["fg_min"])
                    if timing is not None:
                        timing["lk_steps"] += 1
                        timing["masked_steps"] += int(masked)
                        timing["dropped_steps"] += int(dropped)
        elif prev is not None:
            for tr in tracks:
                old = tr.box
                tr.box, tr.conf, tr.fb = flow_box(prev, cur, old)
                if carrier == "lkv":
                    tr.box, blended = velocity_step(
                        tr.box, old, tr.conf, tr.velocity(), carrier_cfg["vel_conf"],
                        carrier_cfg["vel_weight"])
                    if timing is not None:
                        timing["lk_steps"] = timing.get("lk_steps", 0) + 1
                        timing["vel_steps"] = timing.get("vel_steps", 0) + int(blended)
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
                tracks[i].note_det(t, d[j])
                pairs_sig.append((tracks[i], d[j]))
            for i in ut:
                tracks[i].misses += 1
            tracks = [tr for tr in tracks if tr.misses <= MAX_MISSES]
            for j in ud:
                tracks.append(Track(next_id, d[j].copy()))
                tracks[-1].note_det(t, d[j])
                pairs_sig.append((tracks[-1], d[j]))
                next_id += 1
            if sot:   # matched and new tracks: fresh tracker on the detection box
                for tr, _ in pairs_sig:
                    sot_init(tr, bgr)
                alive = {tr.tid for tr in tracks}
                for tid in [k for k in sots if k not in alive]:
                    del sots[tid]
        else:
            since += 1
            snap_now = carrier in ("light", "lightb") or (carrier == "lights" and since in light_at)
            if snap_now and t >= 2 and carrier in ("light", "lights") and timing is not None:
                timing["light_frames"] += 1   # D18: frames the light detector would run on
            if snap_now and t >= 2 and tracks:
                pre = np.array([tr.box for tr in tracks], np.float32).reshape(-1, 4)
                detail = {"pairs": [], "vetoed": [], "snapped": []}
                has_light = t in light_by_frame
                if has_light:
                    st = {} if timing is not None else None
                    out = snap_boxes(pre, light_by_frame[t], carrier_cfg["snap_iou"],
                                     carrier_cfg["snap"], amb_iou=carrier_cfg.get("amb_iou"),
                                     stats=st, detail=detail)
                    out = reacquire_step(pre, out, light_by_frame[t], detail,
                                         carrier_cfg.get("consist_scale"),
                                         carrier_cfg.get("reacq_iou"), stats=st)
                    if st is not None:
                        for k, name in (("pairs", "snap_pairs"), ("vetoed", "snap_vetoed"),
                                        ("consist_rejected", "consist_rejected"),
                                        ("reacq_snapped", "reacq_snapped")):
                            timing[name] = timing.get(name, 0) + st[k]
                else:
                    out = pre.copy()
                if snap_hook is not None:
                    la, ls, li = light_all_by_frame.get(
                        t, (np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int)))
                    detail["light_idx"] = li
                    out = np.array(snap_hook(t, [tr.tid for tr in tracks],
                                             [tr.misses == 0 for tr in tracks], pre, la, ls, out,
                                             detail), np.float32)
                    if out.shape != pre.shape:
                        raise ValueError(f"snap_hook returned shape {out.shape}, want {pre.shape}")
                if has_light or snap_hook is not None:   # D10: boxes untouched without light boxes
                    for tr, b in zip(tracks, out):
                        tr.box = b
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
