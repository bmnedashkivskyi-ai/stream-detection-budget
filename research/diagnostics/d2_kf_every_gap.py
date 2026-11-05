"""D2 diagnosis (Ledger Ruling 2026-11-05 "D2 stop OC-013 fired: diagnose the
Kalman every-frame gap before deciding"). Exploratory, dev only, no trigger.

Variants of the Kalman tracker of sdb/kalman.py, each one change from the
frozen tracker (V0), scored with TrackEval on the 5 dev sequences under
every-frame and phase-0 stride 16 schedules:
  V0  as in sdb/kalman.py (reported box = posterior at a matched call)
  V1  reported box = the matched detection box at a call frame (posterior
      otherwise); association and filter unchanged
  V2  after each update the aspect ratio a is set to the measured one and
      va = 0 (tests whether the 1e-1 aspect measurement noise freezes w)
  V3  V1 + V2
Prints one line per (variant, schedule): combined HOTA, DetA, AssA.
Also prints, for V0 every-frame, the mean IoU between each matched track's
posterior box and its detection box (how far the reported box lags).
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sdb import kalman as K  # noqa: E402
from sdb.evaluate import evaluate  # noqa: E402
from sdb.track import IOU_MATCH, MAX_MISSES, iou_matrix, match, stride_schedule, write_mot  # noqa: E402

SEQS = ["dancetrack0006", "dancetrack0008", "dancetrack0012", "dancetrack0032", "dancetrack0051"]
DATA = ROOT / "data/dancetrack/train1"
DETS = ROOT / "runs/dets/train1"


def run_variant(n_frames: int, dets: dict, k: int, report_det: bool, aspect_det: bool,
                lag: list | None = None):
    by_frame = {}
    keep = dets["scores"] >= K.DET_SCORE
    for f in np.unique(dets["frame"][keep]):
        b = dets["boxes"][keep & (dets["frame"] == f)].astype(np.float64)
        by_frame[int(f)] = b[(b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])]
    kf = K.KalmanXYAH()
    tracks: list[K.KTrack] = []
    det_box: dict[int, np.ndarray] = {}
    nid, rows = 1, []
    for t in range(1, n_frames + 1):
        det_box.clear()
        if t >= 2:
            for tr in tracks:
                tr.mean, tr.cov = kf.predict(tr.mean, tr.cov)
        if t == 1 or (t - 1) % k == 0:
            d = by_frame.get(t, np.zeros((0, 4)))
            tb = np.array([tr.box for tr in tracks], np.float64).reshape(-1, 4)
            if len(tb) and not np.isfinite(tb).all():
                tb = np.nan_to_num(tb, nan=-1e9, posinf=1e9, neginf=-1e9)
            mp, ut, ud = match(tb, d, IOU_MATCH)
            for i, j in mp:
                tr = tracks[i]
                z = K.xyxy_to_xyah(d[j])
                tr.mean, tr.cov = kf.update(tr.mean, tr.cov, z)
                if aspect_det:
                    tr.mean[2], tr.mean[6] = z[2], 0.0
                tr.misses = 0
                det_box[tr.tid] = d[j]
                if lag is not None:
                    lag.append(float(iou_matrix(tr.box[None].astype(np.float32),
                                                d[j][None].astype(np.float32))[0, 0]))
            for i in ut:
                tracks[i].misses += 1
            tracks = [tr for tr in tracks if tr.misses <= MAX_MISSES]
            for j in ud:
                m, c = kf.initiate(K.xyxy_to_xyah(d[j]))
                tracks.append(K.KTrack(nid, m, c))
                det_box[nid] = d[j]
                nid += 1
        for tr in tracks:
            if K._reportable(tr):
                b = det_box[tr.tid] if (report_det and tr.tid in det_box) else tr.box
                rows.append((t, tr.tid, b[0], b[1], b[2] - b[0], b[3] - b[1], 1.0))
    return rows


def main() -> int:
    variants = {"V0": (False, False), "V1": (True, False), "V2": (False, True), "V3": (True, True)}
    with tempfile.TemporaryDirectory() as tmp:
        for name, (rd, ad) in variants.items():
            for k in (1, 16):
                out = Path(tmp) / f"{name}_s{k}"
                frames, lag = {}, ([] if (name == "V0" and k == 1) else None)
                for q in SEQS:
                    dets = dict(np.load(DETS / f"{q}.npz"))
                    n = int(dets["n_frames"])
                    frames[q] = n
                    write_mot(run_variant(n, dets, k, rd, ad, lag), out / f"{q}.txt")
                r = evaluate(DATA, out, frames)["COMBINED_SEQ"]
                print(f"{name} stride{k}: HOTA={r['HOTA']!r} DetA={r['DetA']!r} AssA={r['AssA']!r}",
                      flush=True)
                if lag is not None:
                    print(f"V0 every-frame posterior-vs-detection IoU: mean={np.mean(lag)!r} "
                          f"p10={np.percentile(lag, 10)!r} n={len(lag)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
