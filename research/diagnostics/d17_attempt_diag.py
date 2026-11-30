"""D17 dev attempt diagnostics (exploratory, SportsMOT train): per-sequence 12-phase means of the
attempt against the D15 dev base (results/d15_dev_d10.csv), and the lkb/snap counters from the
timing files (sot counters). Usage: .venv/bin/python research/diagnostics/d15_attempt_diag.py NN
"""
import csv
import json
import sys
from collections import defaultdict

import numpy as np

NN = sys.argv[1]
BASE = "results/d15_dev_d10.csv"
CAND = f"results/d17_dev_attempt{NN}.csv"
METRICS = ["HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW"]


def seq_means(path):
    rows = [r for r in csv.DictReader(open(path)) if r["schedule"] == "stride12"]
    assert len(rows) == 540, (path, len(rows))
    by = defaultdict(list)
    for r in rows:
        by[r["seq"]].append([float(r[k]) for k in METRICS])
    seqs = sorted(by)
    assert all(len(by[s]) == 12 for s in seqs)
    return seqs, np.array([np.mean(by[s], axis=0) for s in seqs])


sb, b = seq_means(BASE)
sc, c = seq_means(CAND)
assert sb == sc and len(sb) == 45
print(f"n sequences {len(sb)}")
print("| arm | " + " | ".join(METRICS) + " |")
for name, m in (("D10 (dev base)", b), (f"sotg attempt {NN}", c)):
    print(f"| {name} | " + " | ".join(f"{v:.2f}" for v in m.mean(axis=0)) + " |")
d = c - b
for i, k in enumerate(METRICS):
    better = int((d[:, i] < 0).sum()) if k == "IDSW" else int((d[:, i] > 0).sum())
    print(f"diff {k} mean {d[:, i].mean():+.3f} median {np.median(d[:, i]):+.3f} "
          f"better on {better}/45")


def jobs(path):
    j = json.load(open(path + ".timing.json"))["jobs"]
    assert len(j) == 540
    return j


def tot(j, k):
    return sum(x[k] for x in j)


jb, jc = jobs(BASE), jobs(CAND)
up = tot(jc, "sot_updates")
print(f"sot_updates {up} sot_kept {tot(jc, 'sot_kept')} ({tot(jc, 'sot_kept') / up:.4f}) "
      f"sot_inits {tot(jc, 'sot_inits')} sot_init_failed {tot(jc, 'sot_init_failed')}")
print(f"sotg_ambiguous {tot(jc, 'sotg_ambiguous')} ({tot(jc, 'sotg_ambiguous') / up:.4f})")
print(f"flow_ms_mean mean: base {np.mean([x['flow_ms_mean'] for x in jb]):.2f} "
      f"attempt {np.mean([x['flow_ms_mean'] for x in jc]):.2f}")
order = np.argsort(d[:, METRICS.index("IDSW")])[::-1]
print("largest IDSW increases: " + ", ".join(f"{sb[i]} {d[i, METRICS.index('IDSW')]:+.2f} (base {b[i, METRICS.index('IDSW')]:.2f})" for i in order[:5]))

s3, c3 = seq_means("results/d16_dev_attempt03.csv")
assert s3 == sc
d3 = c - c3
print("against D16 attempt 03 (sot, nano): " + ", ".join(f"{k} {d3[:, i].mean():+.3f}" for i, k in enumerate(METRICS)))
