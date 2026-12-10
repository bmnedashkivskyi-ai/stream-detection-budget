"""D24 reported (not gated) numbers for the outcome note, from tracked raw files.

Run from the repo root: .venv/bin/python research/diagnostics/d24_reported.py
Reads results/d24_pp22_lk.csv, results/d24_pp22_d10.csv (+ .timing.json), results/d23_train2_lk.csv.
Per video each arm is the mean over its phases; then the mean over the 40 videos. Paired bootstrap CIs:
10,000 resamples over videos, numpy default_rng(20261209), percentiles 2.5 / 97.5 (the D23 train2 line uses default_rng(20261208), as in D23).
"""
import csv
import json
from collections import defaultdict

import numpy as np

COLS = ("HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW", "calls")


def per_seq(path, schedule):
    acc = defaultdict(list)
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r["schedule"] == schedule:
                acc[r["seq"]].append({c: float(r[c]) for c in COLS})
    return {s: {c: np.mean([x[c] for x in v]) for c in COLS} for s, v in sorted(acc.items())}


def ci(d, seed=20261209):
    idx = np.random.default_rng(seed).integers(0, len(d), (10000, len(d)))
    m = d[idx].mean(axis=1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def diff(a, b, col):
    seqs = sorted(a)
    assert seqs == sorted(b)
    return np.array([a[s][col] - b[s][col] for s in seqs])


lk = {s: per_seq("results/d24_pp22_lk.csv", s) for s in ("every", "stride4", "stride8", "stride12", "stride16")}
d10 = per_seq("results/d24_pp22_d10.csv", "stride12")
assert len(d10) == 40 and all(len(v) == 40 for v in lk.values())
print("RT-DETR PersonPath22 means over 40 videos (HOTA, DetA, AssA, MOTA, IDF1, IDSW, calls per video):")
for name, arm in [*(("LK " + k, v) for k, v in lk.items()), ("D10 stride12", d10)]:
    print(f"  {name}: " + ", ".join(f"{c}={np.mean([arm[s][c] for s in arm]):.2f}" for c in COLS))
for col in ("HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW"):
    m, lo, hi = ci(diff(d10, lk["stride8"], col))
    print(f"D10 s12 - LK s8 {col}: mean {m:.3f} CI [{lo:.3f}, {hi:.3f}]")
for col in ("HOTA", "DetA", "AssA", "IDSW"):
    m, lo, hi = ci(diff(d10, lk["stride12"], col))
    print(f"D10 s12 - LK s12 (equal calls) {col}: mean {m:.3f} CI [{lo:.3f}, {hi:.3f}]")
for col in ("HOTA", "IDSW"):
    m, lo, hi = ci(diff(lk["stride8"], lk["stride12"], col))
    print(f"LK s8 - LK s12 {col}: mean {m:.3f} CI [{lo:.3f}, {hi:.3f}]")
d = diff(d10, lk["stride8"], "HOTA")
print(f"D10 s12 - LK s8 HOTA: median {np.median(d):.3f}; negative on {int((d < 0).sum())} of {len(d)} videos")
e = diff(lk["stride8"], lk["stride12"], "HOTA")
print(f"LK s8 - LK s12 HOTA positive on {int((e > 0).sum())} of {len(e)} videos")
i = diff(d10, lk["stride8"], "IDSW")
print(f"D10 s12 - LK s8 IDSW negative on {int((i < 0).sum())} of {len(i)} videos")
jobs = json.load(open("results/d24_pp22_d10.csv.timing.json"))["jobs"]
lf = sum(j["light_frames"] for j in jobs)
fr = sum(j["frames"] for j in jobs)
print(f"D10 light-detector frames {lf} of {fr} video-phase frames ({100 * lf / fr:.1f}%)")
t8 = per_seq("results/d23_train2_lk.csv", "stride8")
t12 = per_seq("results/d23_train2_lk.csv", "stride12")
m, lo, hi = ci(diff(t8, t12, "HOTA"), seed=20261208)
print(f"DanceTrack train2 (D23) LK s8 - LK s12 HOTA: mean {m:.3f} CI [{lo:.3f}, {hi:.3f}]")
