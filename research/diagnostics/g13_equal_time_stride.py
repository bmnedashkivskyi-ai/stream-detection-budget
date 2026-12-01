"""Goal 13 grounding (exploratory, SportsMOT train = dev only): detector time per frame (the
G-0044 / OC-143 definition: (calls x E + light_frames x L) / frames, E and L the per-sequence mean
ms_per_frame of the expensive and light caches, frame 1 excluded; mean over phases, then over
sequences) of the D10 carrier at stride 12 (results/d15_dev_d10.csv; light frames = non-call frames
t >= 2, OC-142) and of LK at stride s for s = 2..8 (calls = phase-mean call count of a stride-s
schedule, computed as ceil-style counts from frames; LK has no light frames).
Usage: .venv/bin/python research/diagnostics/g13_equal_time_stride.py"""
import csv
from collections import defaultdict

import numpy as np

E, L = {}, {}
rows = defaultdict(list)
for r in csv.DictReader(open("results/d15_dev_d10.csv")):
    if r["schedule"] == "stride12":
        rows[r["seq"]].append((int(r["phase"]), int(r["calls"]), int(r["frames"])))
for s in rows:
    E[s] = float(np.load(f"runs/dets/sportsmot_train/{s}.npz")["ms_per_frame"][1:].mean())
    L[s] = float(np.load(f"runs/dets_light/sportsmot_train/{s}.npz")["ms_per_frame"][1:].mean())


def lk_calls(n, stride, phase):
    # frame 1 is always a call; then frames t with (t - 1 - phase) % stride == 0 for t >= 2
    return 1 + sum(1 for t in range(2, n + 1) if (t - 1 - phase) % stride == 0)


d10 = np.mean([np.mean([(c * E[s] + (f - c) * L[s]) / f for _, c, f in rows[s]]) for s in rows])
print(f"D10 stride 12: {d10:.3f} ms per frame (light frames = frames - calls)")
for st in range(2, 9):
    t = np.mean([np.mean([lk_calls(f, st, p) * E[s] / f for p in range(st)])
                 for s, rr in rows.items() for f in [rr[0][2]]])
    print(f"LK stride {st}: {t:.3f} ms per frame")
