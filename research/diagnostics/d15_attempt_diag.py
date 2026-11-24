"""D15 dev attempt diagnostics (exploratory, SportsMOT train): per-sequence 12-phase means of the
attempt against the D15 dev base (results/d15_dev_d10.csv), and the lkb/snap counters from the
timing files. Usage: .venv/bin/python research/diagnostics/d15_attempt_diag.py NN
"""
import csv
import json
import sys
from collections import defaultdict

import numpy as np

NN = sys.argv[1]
BASE = "results/d15_dev_d10.csv"
CAND = f"results/d15_dev_attempt{NN}.csv"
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
for name, m in (("D10 (dev base)", b), (f"lightb attempt {NN}", c)):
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
print(f"snap_pairs base {tot(jb, 'snap_pairs')} attempt {tot(jc, 'snap_pairs')} "
      f"ratio {tot(jc, 'snap_pairs') / tot(jb, 'snap_pairs'):.4f}")
print(f"snap_vetoed base {tot(jb, 'snap_vetoed')} attempt {tot(jc, 'snap_vetoed')}")
lk = tot(jc, "lk_steps")
print(f"lk_steps {lk} masked {tot(jc, 'masked_steps')} ({tot(jc, 'masked_steps') / lk:.3f}) "
      f"dropped {tot(jc, 'dropped_steps')} ({tot(jc, 'dropped_steps') / lk:.3f})")
per = defaultdict(lambda: [0, 0])
for x in jc:
    per[x["seq"]][0] += x["masked_steps"]
    per[x["seq"]][1] += x["lk_steps"]
q = np.percentile([m / s for m, s in per.values()], [25, 50, 75])
print("masked share per-sequence quartiles " + " / ".join(f"{v:.3f}" for v in q))
print(f"flow_ms_mean mean: base {np.mean([x['flow_ms_mean'] for x in jb]):.2f} "
      f"attempt {np.mean([x['flow_ms_mean'] for x in jc]):.2f}")
