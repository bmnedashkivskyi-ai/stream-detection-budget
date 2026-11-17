"""Goal 09 prior evidence (exploratory dev, SportsMOT train, 45 sequences; existing runs only):
D13 attempt 01 (lkb, configs/d13_attempt01.json, results/d13_dev_attempt01.csv, stride12) against
LK stride 12 (results/d10_dev_base.csv, stride12), both 12-phase means per sequence. For HOTA,
MOTA and IDSW: mean paired difference, sequences where the candidate is better, the lower and
upper bounds of the 95% paired bootstrap CI (seed 20261117, 10,000 resamples) and the t lower
bound.

Usage: python research/diagnostics/goal09_dev_vs_lk12.py
"""
import collections
import csv
import math

import numpy as np
from scipy import stats

CAND = "results/d13_dev_attempt01.csv"
BASE = "results/d10_dev_base.csv"
SEED = 20261117


def per_seq(path, col):
    r = collections.defaultdict(dict)
    for x in csv.DictReader(open(path)):
        if x["schedule"] == "stride12":
            r[x["seq"]][int(x["phase"])] = float(x[col])
    assert len(r) == 45 and all(sorted(v) == list(range(12)) for v in r.values()), path
    return {q: float(np.mean(list(v.values()))) for q, v in r.items()}


def main():
    print(f"{CAND} stride12 - {BASE} stride12, 45 sequences, 12-phase means; bootstrap seed {SEED}")
    for col in ("HOTA", "MOTA", "IDSW"):
        c, b = per_seq(CAND, col), per_seq(BASE, col)
        seqs = sorted(c)
        d = np.array([c[q] - b[q] for q in seqs])
        idx = np.random.default_rng(SEED).integers(0, 45, size=(10000, 45))
        m = d[idx].mean(axis=1)
        lo, hi = np.percentile(m, 2.5), np.percentile(m, 97.5)
        t_lo = d.mean() - stats.t.ppf(0.975, 44) * d.std(ddof=1) / math.sqrt(45)
        better = int((d < 0).sum()) if col == "IDSW" else int((d > 0).sum())
        print(f"{col}: mean {d.mean():+.4f}; better on {better}/45; boot 95% CI [{lo:+.4f}, {hi:+.4f}]; "
              f"t lower {t_lo:+.4f}")


if __name__ == "__main__":
    main()
