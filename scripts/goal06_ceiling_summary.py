"""Summary table of the Goal 06 selection analysis (exploratory dev): per-sequence HOTA means
(DetA, AssA, IDSW) over the 20 train1 sequences, and the gate statistic against LK stride 8.
Usage: PYTHONPATH=. python scripts/goal06_ceiling_summary.py"""
import collections
import csv
import statistics as st

import numpy as np

from sdb.gate_stats import _ci_lower


def ps(f, s):
    r = collections.defaultdict(lambda: collections.defaultdict(list))
    for x in csv.DictReader(open(f)):
        if x["schedule"] == s:
            for c in ["HOTA", "DetA", "AssA", "IDSW"]:
                r[x["seq"]][c].append(float(x[c]))
    return {q: {c: st.mean(v) for c, v in d.items()} for q, d in r.items()}


lk8 = ps("results/d8_dev_base.csv", "stride8")
S = {"LK s8": lk8, "LK s12": ps("results/d8_dev_base.csv", "stride12"),
     "RAFT02 s12": ps("results/d8_dev_attempt02.csv", "stride12"),
     "oracle trans s12": ps("results/goal06_ceiling_dev.csv", "oracle_trans_stride12"),
     "oracle full s12": ps("results/goal06_ceiling_dev.csv", "oracle_full_stride12"),
     "LK every": ps("results/goal06_every_dev.csv", "every")}
seqs = sorted(lk8)
for n, d in S.items():
    diff = np.array([d[q]["HOTA"] - lk8[q]["HOTA"] for q in seqs])
    print(f"{n:18s}", {c: round(st.mean(d[q][c] for q in seqs), 2) for c in ["HOTA", "DetA", "AssA", "IDSW"]},
          "diff vs LK s8 %.2f" % diff.mean(), "CI lower %.2f" % _ci_lower(diff))
