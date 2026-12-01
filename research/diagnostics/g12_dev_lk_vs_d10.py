"""Goal 12 grounding (exploratory, SportsMOT train = dev only): per-sequence differences against
LK at stride 8 (results/d10_dev_base.csv, schedule stride8, 8-phase means) of LK at stride 12 (same
file, stride12, 12-phase means) and of the D10 carrier at stride 12 (results/d15_dev_d10.csv,
12-phase means); mean over the 45 sequences and paired bootstrap 95% CI (10,000 draws, seed
20261125). Usage: .venv/bin/python research/diagnostics/g12_dev_lk_vs_d10.py"""
import csv
from collections import defaultdict

import numpy as np

KEYS = ("HOTA", "IDSW", "MOTA")


def means(path, sched):
    d = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(path)):
        if r["schedule"] == sched:
            for k in KEYS:
                d[r["seq"]][k].append(float(r[k]))
    return {s: {k: np.mean(v) for k, v in m.items()} for s, m in d.items()}


lk8 = means("results/d10_dev_base.csv", "stride8")
arms = (("LK stride 12", means("results/d10_dev_base.csv", "stride12")),
        ("D10 stride 12", means("results/d15_dev_d10.csv", "stride12")))
seqs = sorted(lk8)
rng = np.random.default_rng(20261125)
for name, a in arms:
    assert sorted(a) == seqs
    for k in KEYS:
        d = np.array([a[s][k] - lk8[s][k] for s in seqs])
        b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
        print(f"{name} - LK stride 8, {k}: mean {d.mean():+.3f}, 95% CI "
              f"[{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}], n {len(d)}")
