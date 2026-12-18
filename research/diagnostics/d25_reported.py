"""D25 reported (not gated) numbers for the outcome note, from tracked raw files.

Run from the repo root: .venv/bin/python research/diagnostics/d25_reported.py
Reads results/d25_gate_{lk,d10,d10_05}.csv and their *_vis.csv rescorings (+ results/d25_gate_d10.csv.timing.json),
results/d25_dev_lk8.csv and results/d25_dev_d10_t{03,04,05,06,07}.csv.
Per video each arm is the mean over its phases; then the mean over the videos. Paired bootstrap CIs:
10,000 resamples over videos, numpy default_rng(20261210) (the gates' seed), percentiles 2.5 / 97.5.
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


def ci(d, seed=20261210):
    idx = np.random.default_rng(seed).integers(0, len(d), (10000, len(d)))
    m = d[idx].mean(axis=1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def diff(a, b, col):
    seqs = sorted(a)
    assert seqs == sorted(b)
    return np.array([a[s][col] - b[s][col] for s in seqs])


def line(label, a, b, col):
    d = diff(a, b, col)
    m, lo, hi = ci(d)
    print(f"{label} {col}: mean {m:.3f} CI [{lo:.3f}, {hi:.3f}]; negative on {int((d < 0).sum())} of {len(d)}")


for gt, sfx in (("amodal", ""), ("visible", "_vis")):
    lk8 = per_seq(f"results/d25_gate_lk{sfx}.csv", "stride8")
    lk12 = per_seq(f"results/d25_gate_lk{sfx}.csv", "stride12")
    d10 = per_seq(f"results/d25_gate_d10{sfx}.csv", "stride12")
    d05 = per_seq(f"results/d25_gate_d10_05{sfx}.csv", "stride12")
    assert all(len(x) == 40 for x in (lk8, lk12, d10, d05))
    print(f"== gate set, 40 videos, {gt} boxes; means (HOTA, DetA, AssA, MOTA, IDF1, IDSW, calls per video-phase):")
    for name, arm in (("LK s8", lk8), ("LK s12", lk12), ("D10 s12 (0.3)", d10), ("D10 s12 (0.5)", d05)):
        print(f"  {name}: " + ", ".join(f"{c}={np.mean([arm[s][c] for s in arm]):.2f}" for c in COLS))
    for col in ("HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW"):
        line(f"[{gt}] D10 s12 (0.3) - LK s8", d10, lk8, col)
    for col in ("HOTA", "DetA", "AssA", "IDSW"):
        line(f"[{gt}] D10 s12 (0.3) - LK s12 (equal calls)", d10, lk12, col)
    line(f"[{gt}] D10 s12 (0.3) - D10 s12 (0.5)", d10, d05, "HOTA")
    line(f"[{gt}] D10 s12 (0.5) - LK s8", d05, lk8, "HOTA")
    line(f"[{gt}] LK s8 - LK s12", lk8, lk12, "HOTA")

print("== dev set, 20 videos, amodal boxes")
dlk = per_seq("results/d25_dev_lk8.csv", "stride8")
dev = {t: per_seq(f"results/d25_dev_d10_t{t}.csv", "stride12") for t in ("03", "04", "05", "06", "07")}
assert len(dlk) == 20 and all(len(v) == 20 for v in dev.values())
for t, arm in dev.items():
    print(f"  D10 s12 ({t[0]}.{t[1]}) mean HOTA {np.mean([arm[s]['HOTA'] for s in arm]):.3f}")
print(f"  LK s8 mean HOTA {np.mean([dlk[s]['HOTA'] for s in dlk]):.3f}")
line("[dev] D10 s12 (0.3) - LK s8", dev["03"], dlk, "HOTA")
line("[dev] D10 s12 (0.3) - D10 s12 (0.5)", dev["03"], dev["05"], "HOTA")

jobs = json.load(open("results/d25_gate_d10.csv.timing.json"))["jobs"]
lf = sum(j["light_frames"] for j in jobs)
fr = sum(j["frames"] for j in jobs)
print(f"gate D10 (0.3) light-detector frames {lf} of {fr} video-phase frames ({100 * lf / fr:.1f}%)")
