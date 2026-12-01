"""D18 dev diagnostic (exploratory, SportsMOT train only): per-sequence phase means of an attempt
(results/d18_dev_attemptNN.csv, stride12) against LK stride 8 and LK stride 12
(results/d10_dev_base.csv) and the D10 carrier (results/d15_dev_d10.csv): mean difference, paired
bootstrap 95% CI (10,000 draws, seed 20261125) and sequences better; plus snap pairs per light
frame. Usage: .venv/bin/python research/diagnostics/d18_attempt_diag.py NN"""
import csv
import json
import sys
from collections import defaultdict

import numpy as np

KEYS = ("HOTA", "DetA", "AssA", "MOTA", "IDSW")


def means(path, sched):
    d = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(path)):
        if r["schedule"] == sched:
            for k in KEYS:
                d[r["seq"]][k].append(float(r[k]))
    return {s: {k: np.mean(v) for k, v in m.items()} for s, m in d.items()}


nn = sys.argv[1]
att = f"results/d18_dev_attempt{nn}.csv"
a = means(att, "stride12")
refs = (("LK stride 8", means("results/d10_dev_base.csv", "stride8")),
        ("LK stride 12", means("results/d10_dev_base.csv", "stride12")),
        ("D10", means("results/d15_dev_d10.csv", "stride12")))
seqs = sorted(a)
for name, b in refs:
    assert sorted(b) == seqs
    rng = np.random.default_rng(20261125)
    for k in KEYS:
        d = np.array([a[s][k] - b[s][k] for s in seqs])
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
        better = int((d < 0).sum()) if k == "IDSW" else int((d > 0).sum())
        print(f"attempt {nn} - {name}, {k}: mean {d.mean():+.3f}, 95% CI [{np.percentile(bs, 2.5):+.3f}, "
              f"{np.percentile(bs, 97.5):+.3f}], better on {better}/{len(d)}")
jobs = json.load(open(att + ".timing.json"))["jobs"]
lf = sum(j["light_frames"] for j in jobs)
fr = sum(j["frames"] for j in jobs)
print(f"light frames {lf} of {fr} ({lf / fr:.4f}); snap pairs per light frame {sum(j['snap_pairs'] for j in jobs) / lf:.2f}")
