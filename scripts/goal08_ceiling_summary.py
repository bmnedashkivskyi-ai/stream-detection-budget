"""Goal 08 grounding summary (exploratory dev, SportsMOT train, 45 sequences): per-sequence means
of HOTA, DetA, AssA, MOTA, IDSW for LK stride 8 / stride 12 (results/d10_dev_base.csv), D10 attempt 01
(results/d10_dev_attempt01.csv) and the oracle carriers at stride 12 (results/goal08_ceiling_dev.csv),
and against LK stride 8: the mean HOTA difference with the gate's CI lower bound (paired bootstrap,
seed 20261113 as G-0020), the mean MOTA and IDSW differences, and the number of sequences with a
lower MOTA. Usage: PYTHONPATH=. python scripts/goal08_ceiling_summary.py"""
import collections
import csv
import statistics as st

import numpy as np

M = ["HOTA", "DetA", "AssA", "MOTA", "IDSW"]


def ps(f, s):
    r = collections.defaultdict(lambda: collections.defaultdict(list))
    for x in csv.DictReader(open(f)):
        if x["schedule"] == s:
            for c in M:
                r[x["seq"]][c].append(float(x[c]))
    return {q: {c: st.mean(v) for c, v in d.items()} for q, d in r.items()}


def ci_lower(d, seed=20261113, n_boot=10000):
    idx = np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))
    return float(np.percentile(d[idx].mean(axis=1), 2.5))


lk8 = ps("results/d10_dev_base.csv", "stride8")
S = {"LK s8": lk8, "LK s12": ps("results/d10_dev_base.csv", "stride12"),
     "D10 attempt 01 s12": ps("results/d10_dev_attempt01.csv", "stride12"),
     "oracle trans s12": ps("results/goal08_ceiling_dev.csv", "oracle_trans_stride12"),
     "oracle full s12": ps("results/goal08_ceiling_dev.csv", "oracle_full_stride12")}
seqs = sorted(lk8)
assert len(seqs) == 45 and all(sorted(d) == seqs for d in S.values())
print("| arm | " + " | ".join(M) + " | HOTA diff vs LK s8 | CI lower | MOTA diff | MOTA lower on | IDSW diff |")
print("|---|" + "---|" * (len(M) + 5))
for n, d in S.items():
    dh = np.array([d[q]["HOTA"] - lk8[q]["HOTA"] for q in seqs])
    dm = np.array([d[q]["MOTA"] - lk8[q]["MOTA"] for q in seqs])
    di = np.array([d[q]["IDSW"] - lk8[q]["IDSW"] for q in seqs])
    print(f"| {n} | " + " | ".join(f"{st.mean(d[q][c] for q in seqs):.2f}" for c in M)
          + f" | {dh.mean():+.2f} | {ci_lower(dh):+.2f} | {dm.mean():+.2f} | {int((dm < 0).sum())}/45 | {di.mean():+.2f} |")
