import csv
from collections import defaultdict
import numpy as np

BAD = -1000000000.0


def load(path, sched, nph):
    d = defaultdict(lambda: defaultdict(list))
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["schedule"] == sched:
                d[r["seq"]][int(r["phase"])].append(float(r["HOTA"]))
    return d


def ok(d, nph):
    if len(d) != 25:
        return False
    for s, ph in d.items():
        if sorted(ph) != list(range(nph)) or any(len(v) != 1 for v in ph.values()):
            return False
    return True


def main():
    a = load("results/d9_val_gate.csv", "stride12", 12)
    b = load("results/d7_val_gate.csv", "stride8", 8)
    if not (ok(a, 12) and ok(b, 8) and set(a) == set(b)):
        return BAD
    seqs = sorted(a)
    d = np.array([np.mean([a[s][p][0] for p in range(12)]) - np.mean([b[s][p][0] for p in range(8)]) for s in seqs])
    idx = np.random.default_rng(20261107).integers(0, 25, size=(10000, 25))
    m = d[idx].mean(axis=1)
    return float(np.percentile(m, 2.5))


print(repr(main()))
