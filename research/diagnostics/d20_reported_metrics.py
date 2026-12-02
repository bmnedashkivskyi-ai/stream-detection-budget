# D20 reported metrics (OC-157; not gated): per-sequence phase means of D10 stride 12 (results/d20_train2_d10.csv)
# and LK stride 8 (results/d20_train2_lk8.csv) on the 20 DanceTrack train2 sequences; differences D10 - LK with
# paired bootstrap 95% CIs over sequences (10,000 draws, seed 20261202), and expensive calls in total.
# Run: .venv/bin/python research/diagnostics/d20_reported_metrics.py
import csv
from collections import defaultdict

import numpy as np

COLS = ["HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW", "calls", "frames"]


def load(path, sched, k):
    by = defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r["schedule"] == sched:
            by[r["seq"]].append(r)
    assert all(sorted(int(r["phase"]) for r in v) == list(range(k)) for v in by.values()), path
    seqs = sorted(by)
    return seqs, {c: np.array([np.mean([float(r[c]) for r in by[s]]) for s in seqs]) for c in COLS}


def boot(d, seed=20261202, b=10000):
    idx = np.random.default_rng(seed).integers(0, len(d), size=(b, len(d)))
    m = d[idx].mean(axis=1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


sd, D = load("results/d20_train2_d10.csv", "stride12", 12)
sl, L = load("results/d20_train2_lk8.csv", "stride8", 8)
assert sd == sl and len(sd) == 20
print("sequences", len(sd))
for c in ["HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW"]:
    d = D[c] - L[c]
    lo, hi = boot(d)
    print(f"{c}: D10 {D[c].mean():.3f}  LK8 {L[c].mean():.3f}  diff {d.mean():.3f}  boot95 [{lo:.3f}, {hi:.3f}]  "
          f"sequences with D10 lower {int(np.sum(d < 0))} of {len(d)}")
print(f"calls (sum over sequences of the phase-mean calls): D10 {D['calls'].sum():.2f}  LK8 {L['calls'].sum():.2f}  "
      f"ratio {D['calls'].sum() / L['calls'].sum():.4f}")
print(f"frames {int(D['frames'].sum())}")
