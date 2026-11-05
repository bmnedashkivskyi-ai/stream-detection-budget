"""D4 diagnosis after a failed attempt (exploratory, dev only, no HOTA).

Runs the given windowed_app config on each dev sequence (LK + AppSignal) and
reports, per sequence: calls, how many were fired by the rule (i), the max
gap (ii) or the catch-up (iii) (first matching condition, in that order), and
gap min / median / max / count of gaps >= 24.
Usage: .venv/bin/python research/diagnostics/d4_attempt_diag.py CONFIG SEQ [SEQ ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sdb.appearance import AppSignal, Embedder  # noqa: E402
from sdb.track import run_sequence  # noqa: E402
from sdb.trigger import WindowedTrigger, parse_trigger_config, split_trigger_params  # noqa: E402

cv2.setNumThreads(1)


def main(cfg_path: str, *seqs: str) -> int:
    params, _ = parse_trigger_config(Path(cfg_path))
    kw, embed_cfg = split_trigger_params(params)
    emb = Embedder(embed_cfg["embed_device"])
    for seq in seqs:
        files = sorted((ROOT / f"data/dancetrack/train1/{seq}/img1").glob("*.jpg"))
        dets = dict(np.load(ROOT / f"runs/dets/train1/{seq}.npz"))
        trig = WindowedTrigger(**kw)
        log = []

        def sched(st):
            gap = st.frames_since_call + 1
            used_before = trig.window_calls if (st.frame - 2) // trig.W == trig._window else 0
            start = 2 + ((st.frame - 2) // trig.W) * trig.W
            e = st.frame - start + 1
            rule = gap >= trig.min_gap and used_before < e // trig.budget + trig.B and trig._rule(st)
            fire = trig(st)
            if fire:
                log.append((st.frame, "rule" if rule else ("max" if gap >= trig.max_gap else "catch")))
            return fire

        _, calls = run_sequence(files, dets, sched, signal=AppSignal(emb))
        fr = np.array([1] + [f for f, _ in log])
        gaps = np.diff(fr)
        kinds = [k for _, k in log]
        print(f"{seq} calls={calls} rule={kinds.count('rule')} max={kinds.count('max')} "
              f"catch={kinds.count('catch')} gap min/median/max={gaps.min()}/{int(np.median(gaps))}/"
              f"{gaps.max()} gaps>=24={int((gaps >= 24).sum())}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
