"""D23 reported (not gated) numbers for the outcome note, from tracked raw files.

Run from the repo root: .venv/bin/python research/diagnostics/d23_reported.py
Reads results/d23_train2_lk.csv, results/d23_train2_d10.csv (+ .timing.json), results/d20_train2_lk8.csv,
results/d20_train2_d10.csv, results/d23_dev_every_t0.5.csv, results/d23_dev_every_t0.6.csv.
Per sequence each arm is the mean over its phases; then the mean over the 20 sequences. Paired bootstrap CIs:
10,000 resamples over sequences, numpy default_rng(20261208), percentiles 2.5 / 97.5.
"""
import csv
import json
from collections import defaultdict

import numpy as np

COLS = ("HOTA", "DetA", "AssA", "MOTA", "IDSW", "calls")


def per_seq(path, schedule):
    acc = defaultdict(list)
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r["schedule"] == schedule:
                acc[r["seq"]].append({c: float(r[c]) for c in COLS})
    return {s: {c: np.mean([x[c] for x in v]) for c in COLS} for s, v in sorted(acc.items())}


def ci(d):
    idx = np.random.default_rng(20261208).integers(0, len(d), (10000, len(d)))
    m = d[idx].mean(axis=1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def diff(a, b, col):
    seqs = sorted(a)
    assert seqs == sorted(b)
    return np.array([a[s][col] - b[s][col] for s in seqs])


lk = {s: per_seq("results/d23_train2_lk.csv", s) for s in ("every", "stride4", "stride8", "stride12", "stride16")}
d10 = per_seq("results/d23_train2_d10.csv", "stride12")
print("RT-DETR train2 means (HOTA, DetA, AssA, MOTA, IDSW, calls per sequence):")
for name, arm in [*(("LK " + k, v) for k, v in lk.items()), ("D10 stride12", d10)]:
    print(f"  {name}: " + ", ".join(f"{c}={np.mean([arm[s][c] for s in arm]):.2f}" for c in COLS))
for col in ("HOTA", "DetA", "AssA", "MOTA", "IDSW"):
    m, lo, hi = ci(diff(d10, lk["stride8"], col))
    print(f"D10 s12 - LK s8 {col}: mean {m:.3f} CI [{lo:.3f}, {hi:.3f}]")
for col in ("HOTA", "IDSW"):
    m, lo, hi = ci(diff(lk["stride8"], lk["stride12"], col))
    print(f"LK s8 - LK s12 {col}: mean {m:.3f} CI [{lo:.3f}, {hi:.3f}]")
d = diff(d10, lk["stride8"], "HOTA")
print(f"D10 s12 - LK s8 HOTA positive on {int((d > 0).sum())} of {len(d)} sequences")
jobs = json.load(open("results/d23_train2_d10.csv.timing.json"))["jobs"]
lf = sum(j["light_frames"] for j in jobs)
fr = sum(j["frames"] for j in jobs)
print(f"D10 light-detector frames {lf} of {fr} sequence-phase frames ({100 * lf / fr:.1f}%)")
f8 = per_seq("results/d20_train2_lk8.csv", "stride8")
f10 = per_seq("results/d20_train2_d10.csv", "stride12")
fd = diff(f10, f8, "HOTA")
m, lo, hi = ci(fd)
print(f"Faster R-CNN (Goal 14) D10 s12 - LK s8 HOTA: mean {m:.3f} CI [{lo:.3f}, {hi:.3f}]; "
      f"means D10 {np.mean([f10[s]['HOTA'] for s in f10]):.2f}, LK s8 {np.mean([f8[s]['HOTA'] for s in f8]):.2f}")
print(f"per-sequence correlation of the RT-DETR and Faster R-CNN differences: r = {np.corrcoef(d, fd)[0, 1]:.3f}")
e5, e6 = per_seq("results/d23_dev_every_t0.5.csv", "every"), per_seq("results/d23_dev_every_t0.6.csv", "every")
m, lo, hi = ci(diff(e6, e5, "HOTA"))
print(f"dev (train1) LK every frame HOTA, threshold 0.6 - 0.5: mean {m:.3f} CI [{lo:.3f}, {hi:.3f}]")
