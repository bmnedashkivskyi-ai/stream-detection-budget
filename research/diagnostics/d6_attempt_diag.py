"""D6 diagnosis after an attempt (exploratory, dev only, no HOTA).

Runs the given windowed_policy config on each dev sequence (LK + AppSignal,
PolicyTrigger) and reports per sequence: calls; how many were fired by the
model rule (i), the max gap (ii) or the catch-up (iii) (first matching
condition, in that order); gap min / median / max / count >= 24; and, over the
frames where rule (i) was consulted, the Spearman of the model's predicted
e_t and of frames since the last call against the true e_t (dev GT, used here
for diagnosis only, never for training).
Usage: .venv/bin/python research/diagnostics/d6_attempt_diag.py CONFIG SEQ [SEQ ...]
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
from sdb.policy import PolicyTrigger, box_error, load_gt  # noqa: E402
from sdb.track import run_sequence  # noqa: E402
from sdb.trigger import parse_trigger_config, split_trigger_params  # noqa: E402

cv2.setNumThreads(1)


def main(cfg_path: str, *seqs: str) -> int:
    params, _ = parse_trigger_config(Path(cfg_path))
    kw, embed_cfg = split_trigger_params(params)
    emb = Embedder(embed_cfg["embed_device"])
    for seq in seqs:
        sdir = ROOT / f"data/dancetrack/train1/{seq}"
        files = sorted((sdir / "img1").glob("*.jpg"))
        dets = dict(np.load(ROOT / f"runs/dets/train1/{seq}.npz"))
        gt = load_gt(sdir)
        trig = PolicyTrigger.from_params(kw)
        log, pred, true, gapc = [], [], [], []
        last = {}
        orig_rule = trig._rule

        def spy_rule(st, _orig=orig_rule):   # records what rule (i) returned at this frame
            r = _orig(st)
            last[st.frame] = r
            return r
        trig._rule = spy_rule

        def sched(st):
            gap = st.frames_since_call + 1
            used_before = trig.window_calls if (st.frame - 2) // trig.W == trig._window else 0
            start = 2 + ((st.frame - 2) // trig.W) * trig.W
            e = st.frame - start + 1
            fire = trig(st)   # computes trig._x first
            consulted = gap >= trig.min_gap and used_before < e // trig.budget + trig.B
            rule = last.get(st.frame, False)
            if consulted:
                p = float(trig.model.predict(trig._x.reshape(1, -1))[0])
                pred.append(p)
                true.append(box_error(gt.get(st.frame, np.zeros((0, 4))), st.track_boxes))
                gapc.append(gap)
            if fire:
                log.append((st.frame, "rule" if rule else ("max" if gap >= trig.max_gap else "catch")))
            return fire

        _, calls = run_sequence(files, dets, sched, signal=AppSignal(emb))
        fr = np.array([1] + [f for f, _ in log])
        gaps = np.diff(fr)
        kinds = [k for _, k in log]
        rp = spearmanr(pred, true)[0]
        rg = spearmanr(gapc, true)[0]
        print(f"{seq} calls={calls} rule={kinds.count('rule')} max={kinds.count('max')} "
              f"catch={kinds.count('catch')} gap min/median/max={gaps.min()}/{int(np.median(gaps))}/"
              f"{gaps.max()} gaps>=24={int((gaps >= 24).sum())} consulted={len(pred)} "
              f"spearman_pred={rp:.3f} spearman_gap={rg:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
