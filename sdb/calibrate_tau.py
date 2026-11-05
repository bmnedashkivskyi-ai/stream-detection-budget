"""Calibrate the trigger threshold tau: the q-th percentile of tracker
confidences of reported tracks at frames >= 2 under phase-0 stride 16.
Prints tau (repr, full precision) last."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from sdb.track import run_sequence, stride_schedule


def recording(inner):
    """Wrap a schedule; collect track_confs of every FrameState it sees."""
    confs: list[float] = []

    def sch(st):
        confs.extend(st.track_confs)
        return inner(st)
    sch.confs = confs
    return sch


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--dets", type=Path, required=True)
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--tracker", choices=["lk", "kalman"], default="lk")
    ap.add_argument("--embed-device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--q", type=float, required=True, help="percentile, e.g. 20")
    a = ap.parse_args(argv)
    import cv2
    cv2.setNumThreads(1)
    all_confs: list[float] = []
    emb = None
    if a.tracker == "kalman":
        from sdb.appearance import Embedder
        emb = Embedder(device=a.embed_device)
    for seq in a.seqs:
        files = sorted((a.data / seq / "img1").glob("*.jpg"))
        dets = dict(np.load(a.dets / f"{seq}.npz"))
        if int(dets["n_frames"]) != len(files):
            raise RuntimeError(f"{seq}: cached {dets['n_frames']} frames, found {len(files)}")
        sch = recording(stride_schedule(16, 0))  # fresh wrapper per sequence
        if emb is None:
            run_sequence(files, dets, sch)
        else:  # the signal supplies conf = app * exp(-unc); tracking is unchanged
            from sdb.appearance import AppUncSignal
            from sdb.kalman import run_sequence_kf
            run_sequence_kf(files, dets, sch, signal=AppUncSignal(emb))
        all_confs.extend(sch.confs)
        print(f"{seq}: {len(sch.confs)} confidences", flush=True)
    print(f"n={len(all_confs)} q={a.q}")
    print(repr(float(np.percentile(all_confs, a.q))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
