"""D3 Named-risk diagnosis after a failed attempt (exploratory, dev only, no HOTA).

Per dev sequence:
  1. Under phase-0 stride 16 with AppSignal attached: Spearman correlation,
     over reported tracks at frames >= 2 with GT, of (a) app and (b) frames
     since the last call with the track's IoU to its best-matching GT box.
  2. Under the given trigger config: call spacing (gaps between calls) and
     how many calls the rule fired versus full credit (C_max).
Usage: .venv/bin/python research/diagnostics/d3_attempt_diag.py CONFIG SEQ [SEQ ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sdb.appearance import AppSignal, Embedder  # noqa: E402
from sdb.track import iou_matrix, run_sequence, stride_schedule  # noqa: E402
from sdb.trigger import BudgetedTrigger, parse_trigger_config, split_trigger_params  # noqa: E402

cv2.setNumThreads(1)


def gt_boxes(seq: str) -> dict[int, np.ndarray]:
    g = np.loadtxt(ROOT / f"data/dancetrack/train1/{seq}/gt/gt.txt", delimiter=",")
    return {int(f): np.c_[x[:, 2], x[:, 3], x[:, 2] + x[:, 4], x[:, 3] + x[:, 5]]
            for f in np.unique(g[:, 0]) for x in [g[g[:, 0] == f]]}


def main(cfg_path: str, *seqs: str) -> int:
    params, _ = parse_trigger_config(Path(cfg_path))
    trig_kw, embed_cfg = split_trigger_params(params)
    emb = Embedder(embed_cfg["embed_device"])
    for seq in seqs:
        files = sorted((ROOT / f"data/dancetrack/train1/{seq}/img1").glob("*.jpg"))
        dets = dict(np.load(ROOT / f"runs/dets/train1/{seq}.npz"))
        gtb = gt_boxes(seq)
        base, rec = stride_schedule(16, 0), []

        def sched(st):
            if st.frame >= 2 and len(st.track_boxes) and st.frame in gtb:
                iou = iou_matrix(st.track_boxes, gtb[st.frame].astype(np.float32)).max(axis=1)
                for c, y in zip(st.track_confs, iou):
                    rec.append((c, st.frames_since_call, y))
            return base(st)

        run_sequence(files, dets, sched, signal=AppSignal(emb))
        a = np.array(rec)
        r_app = spearmanr(a[:, 0], a[:, 2])[0]
        r_since = spearmanr(a[:, 1], a[:, 2])[0]

        trig = BudgetedTrigger(**trig_kw)
        log = []

        def sched2(st):
            n = len(st.track_confs)
            frac = (sum(c < trig.tau for c in st.track_confs) / n) if n else 1.0
            ok_gap = st.frames_since_call + 1 >= trig.min_gap
            fire = trig(st)
            if fire:
                log.append((st.frame, "rule" if (ok_gap and (n == 0 or frac >= trig.phi)) else "full"))
            return fire

        _, calls = run_sequence(files, dets, sched2, signal=AppSignal(emb))
        fr = np.array([1] + [f for f, _ in log])
        gaps = np.diff(fr)
        kinds = [k for _, k in log]
        print(f"{seq} n={len(a)} app={r_app:+.3f} since={r_since:+.3f} | calls={calls} "
              f"rule={kinds.count('rule')} full={kinds.count('full')} "
              f"gap min/median/max={gaps.min()}/{int(np.median(gaps))}/{gaps.max()} "
              f"gaps<=4={int((gaps <= 4).sum())} gaps>=32={int((gaps >= 32).sum())}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
