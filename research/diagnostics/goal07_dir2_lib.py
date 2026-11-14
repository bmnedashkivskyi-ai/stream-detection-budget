"""Goal 07 direction 2 (selection, exploratory, dev GT only): lost-localization events of the D10
carrier between detector calls, their classes H1-H4, and the oracle snap hooks O1-O5.

Own person: the GT id matched to a track's reported box at its last call frame (Hungarian,
IoU >= 0.5); only call frames and reported boxes are used. A lost-localization event is a
(track, frame t): t a non-call frame, the track reported (misses == 0) with an own person g, g
present at t and IoU(reported box, g) < 0.5.

Classes, checked in this order (each event gets exactly one):
  H4      the track was snapped at t to a light box j with IoU(j, g) < 0.5;
  H1      the Hungarian step paired it with a light box j with IoU(j, g) >= 0.5, and the
          ambiguity veto blocked the pair;
  H2*     a light box j with score >= 0.5 and IoU(j, g) >= 0.5 exists but the track was not
          paired with it: H2taken if D10 snapped j to another track (a vetoed pair does not take
          j), else by IoU(pre-snap box, j): H2a >= 0.3 (the band [0.3, 0.5); a value >= 0.5,
          possible when the track was paired with another box, also lands here), H2b [0.1, 0.3),
          H2c [0, 0.1);
  H3low   no such box, but a covering one (IoU(j, g) >= 0.5) with score in [0.2, 0.5);
  H3vlow  no such box, but a covering one with a lower cached score (the cache keeps >= 0.05);
  H3none  no covering light box at any cached score.
H2 (and O2/O3) consider only the qualifying light box with the largest IoU with g; if it is
taken, the event is H2taken (O2/O3: no snap) even when another qualifying box is free.
"Taken" means the same in the classifier and the oracles: snapped to another track.

Oracles (snap hooks for sdb.track.run_sequence; snap "replace"; GT read only through the own
person map and the frame's GT boxes):
  O1  a vetoed pair (i, j) is snapped when IoU(j, g_i) >= 0.5;
  O2  a track not snapped by D10 is snapped to its own person's light box (score >= 0.5, the box
      with the highest IoU with g, IoU >= 0.5), whatever its IoU with the track, unless that box
      is snapped to another track (tracks in index order);
  O3  O2 with score >= 0.2;
  O4  every H4 snap reverted to the pre-snap box (its light box is freed), then O1, then O2,
      then O3 for the tracks still not snapped;
  O5  every reported track with g present gets g's GT box.
"""
from __future__ import annotations

import bisect
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from sdb.track import iou_matrix, match, stride_schedule  # noqa: E402

OWN_IOU = 0.5        # own person match at a call
EVENT_IOU = 0.5      # lost localization: IoU(reported box, g) below this
LIGHT_HI = 0.5       # H2 / O2 light score
LIGHT_LO = 0.2       # H3low / O3 light score
CLASSES = ("H1", "H2a", "H2b", "H2c", "H2taken", "H3low", "H3vlow", "H3none", "H4")
ORACLES = ("O1", "O2", "O3", "O4", "O5")


def load_gt(path: Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """MOT gt.txt (frame, id, x, y, w, h, ...) -> {frame: (ids (K,), boxes (K,4) x1y1x2y2)}."""
    a = np.loadtxt(path, delimiter=",", ndmin=2)
    out = {}
    for f in np.unique(a[:, 0]).astype(int):
        r = a[a[:, 0] == f]
        b = r[:, 2:6].astype(np.float32)
        b[:, 2:] += b[:, :2]
        out[int(f)] = (r[:, 1].astype(np.int64), b)
    return out


def call_frames(n_frames: int, k: int, phase: int) -> list[int]:
    """Detector-call frames of stride k, phase `phase`, as run_sequence makes them."""
    sch = stride_schedule(k, phase)
    return [t for t in range(1, n_frames + 1) if t == 1 or sch(SimpleNamespace(frame=t))]


def _own_at_call(tids, boxes, gt_c) -> dict[int, int]:
    if gt_c is None or not len(tids):
        return {}
    ids, gb = gt_c
    pairs, _, _ = match(np.asarray(boxes, np.float32).reshape(-1, 4), gb, OWN_IOU)
    return {int(tids[i]): int(ids[j]) for i, j in pairs}


def own_person(rows, gt, call_frames) -> dict[tuple[int, int], int]:
    """{(tid, t): gid} for every reported row (t, tid, x, y, w, h, conf) of a non-call frame
    whose track has an own person at its last call frame."""
    calls = sorted(set(call_frames))
    by_t: dict[int, list] = {}
    for t, tid, x, y, w, h, _ in rows:
        by_t.setdefault(int(t), []).append((int(tid), [x, y, x + w, y + h]))
    at_call = {c: _own_at_call([tid for tid, _ in by_t.get(c, [])],
                               [b for _, b in by_t.get(c, [])], gt.get(c)) for c in calls}
    callset = set(calls)
    out = {}
    for t, items in by_t.items():
        if t in callset:
            continue
        c = calls[bisect.bisect_right(calls, t) - 1]
        for tid, _ in items:
            if tid in at_call[c]:
                out[(tid, t)] = at_call[c][tid]
    return out


class OnlineOwn:
    """The own-person map of a run in progress, for oracle hooks whose boxes change association.

    Passed to run_sequence as `signal`: on_frame returns the tracks' own confidences (stride
    schedules ignore them; rows are unchanged), on_match records the reported boxes at each call.
    get((tid, t)) equals own_person(rows, gt, call_frames).get((tid, t)) for the run's rows."""

    def __init__(self, gt, call_frames):
        self.gt, self.calls = gt, sorted(set(call_frames))
        self.at_call: dict[int, dict[int, int]] = {}

    def on_frame(self, t, path, tracks):
        return [tr.conf for tr in tracks]

    def on_match(self, t, path, pairs):
        if t not in self.calls:
            raise RuntimeError(f"OnlineOwn: detector call at frame {t} not in call_frames")
        self.at_call[t] = _own_at_call([tr.tid for tr, _ in pairs], [b for _, b in pairs],
                                       self.gt.get(t))

    def get(self, key, default=None):
        tid, t = key
        k = bisect.bisect_right(self.calls, t) - 1
        if k < 0 or self.calls[k] == t:
            return default
        return self.at_call.get(self.calls[k], {}).get(tid, default)


def _iou1(a, b) -> float:
    return float(iou_matrix(np.asarray(a, np.float32)[None], np.asarray(b, np.float32)[None])[0, 0])


def _own_boxes(t, tids, reported, gt_t, own) -> dict[int, np.ndarray]:
    """{track index: own person's GT box} for reported tracks whose own person is present at t."""
    if gt_t is None:
        return {}
    ids, gb = gt_t
    pos = {int(g): k for k, g in enumerate(ids)}
    res = {}
    for i, tid in enumerate(tids):
        if reported[i]:
            g = own.get((tid, t))
            if g is not None and g in pos:
                res[i] = gb[pos[g]]
    return res


def _to_all(detail, key):
    li = np.asarray(detail.get("light_idx", []), int)
    return [(int(i), int(li[j])) for i, j in detail.get(key, [])]


def classify(t, tids, reported, pre, light_all, light_scores, out, detail, gt_t, own
             ) -> list[tuple[int, str]]:
    """[(tid, class)] for the lost-localization events of frame t (see the module docstring).
    out holds the boxes reported at t; detail indices are mapped to light_all by light_idx."""
    light_all = np.asarray(light_all, np.float32).reshape(-1, 4)
    light_scores = np.asarray(light_scores, np.float32)
    pairs = _to_all(detail, "pairs")
    vetoed = set(_to_all(detail, "vetoed"))
    snapped = dict(_to_all(detail, "snapped"))
    snapped_to = {j: i for i, j in snapped.items()}
    res = []
    for i, gb in _own_boxes(t, tids, reported, gt_t, own).items():
        if _iou1(out[i], gb) >= EVENT_IOU:
            continue
        jg = iou_matrix(light_all, gb[None])[:, 0] if len(light_all) else np.zeros(0, np.float32)
        mine = [j for ii, j in pairs if ii == i]
        if i in snapped and jg[snapped[i]] < EVENT_IOU:
            cls = "H4"
        elif any((i, j) in vetoed and jg[j] >= EVENT_IOU for j in mine):
            cls = "H1"
        elif ((light_scores >= LIGHT_HI) & (jg >= EVENT_IOU)).any():
            j = int(np.argmax(np.where(light_scores >= LIGHT_HI, jg, -1.0)))
            if snapped_to.get(j, i) != i:
                cls = "H2taken"
            else:
                v = _iou1(pre[i], light_all[j])
                cls = "H2a" if v >= 0.3 else "H2b" if v >= 0.1 else "H2c"
        elif ((light_scores >= LIGHT_LO) & (jg >= EVENT_IOU)).any():
            cls = "H3low"
        elif (jg >= EVENT_IOU).any():
            cls = "H3vlow"
        else:
            cls = "H3none"
        res.append((int(tids[i]), cls))
    return res


def make_oracle(name: str, gt, own):
    """A snap_hook for run_sequence implementing oracle `name` (see the module docstring).
    gt: {frame: (ids, boxes)}; own: any mapping with .get((tid, t)) (dict or OnlineOwn)."""
    if name not in ORACLES:
        raise ValueError(f"unknown oracle {name!r}")

    def hook(t, tids, reported, pre, light_all, light_scores, out, detail):
        res = np.array(out, np.float32, copy=True).reshape(-1, 4)
        ob = _own_boxes(t, tids, reported, gt.get(t), own)
        if name == "O5":
            for i, gb in ob.items():
                res[i] = gb
            return res
        la = np.asarray(light_all, np.float32).reshape(-1, 4)
        ls = np.asarray(light_scores, np.float32)
        snapped = dict(_to_all(detail, "snapped"))
        taken = set(snapped.values())
        done = set(snapped)            # tracks snapped by D10 are never re-snapped by O1-O3
        if name == "O4":               # revert H4 snaps
            for i, j in snapped.items():
                if i in ob and _iou1(la[j], ob[i]) < EVENT_IOU:
                    res[i] = pre[i]
                    taken.discard(j)
        if name in ("O1", "O4"):
            for i, j in _to_all(detail, "vetoed"):
                if i in ob and j not in taken and _iou1(la[j], ob[i]) >= EVENT_IOU:
                    res[i] = la[j]
                    taken.add(j)
                    done.add(i)
        thrs = {"O2": (LIGHT_HI,), "O3": (LIGHT_LO,), "O4": (LIGHT_HI, LIGHT_LO)}.get(name, ())
        for thr in thrs:
            for i in sorted(ob):
                if i in done or not len(la):
                    continue
                jg = np.where(ls >= thr, iou_matrix(la, ob[i][None])[:, 0], -1.0)
                j = int(np.argmax(jg))
                if jg[j] >= EVENT_IOU and j not in taken:
                    res[i] = la[j]
                    taken.add(j)
                    done.add(i)
        return res

    return hook
