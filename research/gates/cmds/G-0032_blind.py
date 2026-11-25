import csv
import numpy as np

COL = "HOTA"
BAD = -1000000000.0


def load(path):
    acc = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["schedule"] != "stride12":
                continue
            acc.setdefault(r["seq"], {}).setdefault(int(r["phase"]), []).append(float(r[COL]))
    return acc


def per_seq_mean(acc):
    out = {}
    for s, ph in acc.items():
        if sorted(ph) != list(range(12)) or any(len(v) != 1 for v in ph.values()):
            return None
        out[s] = float(np.mean([ph[p][0] for p in range(12)]))
    return out


C = per_seq_mean(load("results/d15_val_lightb.csv"))
B = per_seq_mean(load("results/d15_val_d10.csv"))
if C is None or B is None or len(C) != 45 or len(B) != 45 or set(C) != set(B):
    print(repr(BAD))
else:
    seqs = sorted(C)
    d = np.array([C[s] - B[s] for s in seqs])
    idx = np.random.default_rng(20261124).integers(0, 45, size=(10000, 45))
    m = d[idx].mean(axis=1)
    val = np.percentile(m, 2.5)
    print(repr(float(val)))
