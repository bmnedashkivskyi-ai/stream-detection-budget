"""Goal 12 grounding (exploratory, dev data only): mean per-frame detector times from the
SportsMOT train detection caches (ms_per_frame, RTX 4070 Ti, batch 1, frame 1 of each sequence
excluded), and the detector time per frame they imply for LK at stride 8 (expensive / 8) and the
D10 carrier at stride 12 (expensive / 12 + light on every frame). MOT17 (gate data) is not read.
Usage: .venv/bin/python research/diagnostics/g12_cache_timing.py"""
import glob

import numpy as np


def ms(d):
    fs = sorted(glob.glob(d + "/*.npz"))
    return len(fs), np.concatenate([np.load(f)["ms_per_frame"][1:] for f in fs]), \
        sum(int(np.load(f)["n_frames"]) for f in fs)


nh, h, fh = ms("runs/dets/sportsmot_train")
nl, l, fl = ms("runs/dets_light/sportsmot_train")
print(f"expensive: {nh} sequences, {fh} frames cached, mean {h.mean():.2f} ms, median {np.median(h):.2f} ms")
print(f"light: {nl} sequences, {fl} frames cached, mean {l.mean():.2f} ms, median {np.median(l):.2f} ms")
print(f"detector ms per frame: LK stride 8 {h.mean() / 8:.2f}, D10 stride 12 {h.mean() / 12 + l.mean():.2f}")
print(f"expensive at stride 12: {h.mean() / 12:.2f} ms per frame; light share of frames at equal time "
      f"with LK stride 8: {(h.mean() / 8 - h.mean() / 12) / l.mean():.3f}")
