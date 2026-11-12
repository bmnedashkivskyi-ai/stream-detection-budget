import csv
from collections import defaultdict
import numpy as np

BAD = -1000000000.0

def load(path, sched, nph):
    d = defaultdict(dict)
    dup = False
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["schedule"] != sched:
                continue
            ph = int(r["phase"])
            if ph in d[r["seq"]]:
                dup = True
            d[r["seq"]].setdefault(ph, []).append(float(r["HOTA"])) if False else None
            d[r["seq"]][ph] = d[r["seq"]].get(ph, []) + [float(r["HOTA"])]
    return d, dup

def check(d, nph):
    for s, p in d.items():
        if sorted(p) != list(range(nph)) or any(len(v) != 1 for v in p.values()):
            return False
    return True

g, _ = load("results/d10_val_gate.csv", "stride12", 12)
l, _ = load("results/d10_val_lk.csv", "stride8", 8)
if len(g) != 45 or set(g) != set(l) or not check(g, 12) or not check(l, 8):
    print(repr(BAD))
else:
    seqs = sorted(g)
    d = np.array([np.mean([g[s][p][0] for p in range(12)]) - np.mean([l[s][p][0] for p in range(8)]) for s in seqs])
    idx = np.random.default_rng(20261110).integers(0, 45, size=(10000, 45))
    m = d[idx].mean(axis=1)
    print(repr(float(np.percentile(m, 2.5))))
