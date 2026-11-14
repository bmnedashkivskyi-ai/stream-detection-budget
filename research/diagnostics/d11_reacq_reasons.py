"""D11: why re-acquisition rarely snaps (exploratory, dev, no GT).

Replays the D11 carrier (configs/d11_attempt01.json, optionally with reacq_iou overridden) at
stride12 phase 0 on every 5th SportsMOT train sequence (9 of 45, sorted listing), with
sdb.track.reacquire_step wrapped by a counting copy of its step 2 (the returned boxes are the
original function's, so the run itself is unchanged). run_sequence calls reacquire_step only on
non-call frames with at least one light box at score >= light_score, so only those frames are
counted: on such a frame every track with no Hungarian pair is "eligible" (non-call frames with no
such box at all are not counted; counting them would only raise the "none" share). Each eligible
track falls in exactly one reason:
  none      - no light box (score >= light_score) at IoU >= reacq_iou at all
  paired    - such boxes exist, but every one is Hungarian-paired with another track
  inconsist - such boxes exist, but none passes the consistency check
  multi     - two or more candidates
  shared    - one candidate, but it has IoU >= reacq_iou with another track
  snapped   - re-acquired
Prints the counts and shares per reacq_iou value.

Run: .venv/bin/python research/diagnostics/d11_reacq_reasons.py 0.1 0.3   (4 workers)
"""
from __future__ import annotations

import collections
import json
import sys
import tempfile
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data/sportsmot/train"
DETS = ROOT / "runs/dets/sportsmot_train"
LIGHT = ROOT / "runs/dets_light/sportsmot_train"
CFG = ROOT / "configs/d11_attempt01.json"
REASONS = ("none", "paired", "inconsist", "multi", "shared", "snapped")


def _job(job):
    seq, cfg_path = job
    import cv2
    cv2.setNumThreads(1)
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    import sdb.track as T
    cnt = collections.Counter()
    orig = T.reacquire_step

    def wrapped(pre, out, light, detail, consist_scale, reacq_iou, stats=None):
        res = orig(pre, out, light, detail, consist_scale, reacq_iou, stats)
        pre_ = np.asarray(pre, np.float32).reshape(-1, 4)
        light_ = np.asarray(light, np.float32).reshape(-1, 4)
        paired_t = {i for i, _ in detail.get("pairs", [])}
        paired_l = {j for _, j in detail.get("pairs", [])}
        if len(pre_) == 0:
            return res
        if len(light_) == 0:
            cnt["none"] += len(pre_) - len(paired_t)
            return res
        hit = T.iou_matrix(pre_, light_) >= reacq_iou
        for i in range(len(pre_)):
            if i in paired_t:
                continue
            near = [j for j in np.flatnonzero(hit[i]) if j not in paired_l]
            cands = [j for j in near if T.consistent(light_[j], pre_[i], consist_scale)]
            if not hit[i].any():
                cnt["none"] += 1
            elif not near:
                cnt["paired"] += 1
            elif not cands:
                cnt["inconsist"] += 1
            elif len(cands) > 1:
                cnt["multi"] += 1
            elif hit[:, cands[0]].sum() != 1:
                cnt["shared"] += 1
            else:
                cnt["snapped"] += 1
        return res

    T.reacquire_step = wrapped
    cfg, _ = T.parse_light_config(Path(cfg_path))
    files = sorted((DATA / seq / "img1").glob("*.jpg"))
    dets = dict(np.load(DETS / f"{seq}.npz"))
    light = dict(np.load(LIGHT / f"{seq}.npz"))
    timing = {}
    T.run_sequence(files, dets, T.stride_schedule(12, 0), carrier="light", light_dets=light,
                   carrier_cfg=cfg, timing=timing)
    assert cnt["snapped"] == timing["reacq_snapped"], (seq, cnt, timing)
    return cnt


def main():
    seqs = sorted(p.name for p in DATA.iterdir())[::5]
    base = json.loads(CFG.read_text())
    tmp = Path(tempfile.mkdtemp())
    for r in sys.argv[1:]:
        cfg = dict(base, reacq_iou=float(r))
        p = tmp / f"reacq_{r}.json"
        p.write_text(json.dumps(cfg))
        with get_context("spawn").Pool(4) as pool:
            tot = sum(pool.map(_job, [(s, str(p)) for s in seqs]), collections.Counter())
        n = sum(tot.values())
        print(f"reacq_iou {r}, {len(seqs)} sequences, phase 0: eligible track-frames {n}")
        for k in REASONS:
            print(f"  {k:9s} {tot[k]:8d}  {tot[k] / n:.3f}")


if __name__ == "__main__":
    main()
