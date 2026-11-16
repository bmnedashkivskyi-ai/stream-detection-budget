"""D13 attempt diagnostics (exploratory dev, SportsMOT train, 45 sequences): per-sequence means of
HOTA, DetA, AssA, MOTA, IDF1, IDSW for LK stride 8 / stride 12 (results/d10_dev_base.csv) and the
attempt (results/d13_dev_attemptNN.csv, stride12); paired differences of the attempt against LK
stride 8 and LK stride 12 (mean, sequences where the attempt is better); and the shares of carried
track steps (misses included) that were masked and that dropped at least one background point
(masked_steps, dropped_steps over lk_steps; all 540 jobs and per-sequence quartiles), from
results/d13_dev_attemptNN.csv.timing.json.
Usage: python research/diagnostics/d13_attempt_diag.py NN"""
import collections
import csv
import json
import statistics as st
import sys

import numpy as np

M = ["HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW"]


def ps(f, s):
    r = collections.defaultdict(lambda: collections.defaultdict(list))
    for x in csv.DictReader(open(f)):
        if x["schedule"] == s:
            for c in M:
                r[x["seq"]][c].append(float(x[c]))
    return {q: {c: st.mean(v) for c, v in d.items()} for q, d in r.items()}


nn = sys.argv[1]
att = f"results/d13_dev_attempt{nn}.csv"
arms = {"LK stride 8": ps("results/d10_dev_base.csv", "stride8"),
        "LK stride 12": ps("results/d10_dev_base.csv", "stride12"),
        f"D13 attempt {nn} s12": ps(att, "stride12")}
seqs = sorted(arms["LK stride 8"])
assert len(seqs) == 45 and all(sorted(d) == seqs for d in arms.values())
print("| arm | " + " | ".join(M) + " |")
print("|---|" + "---|" * len(M))
for n, d in arms.items():
    print(f"| {n} | " + " | ".join(f"{st.mean(d[q][c] for q in seqs):.2f}" for c in M) + " |")
a = arms[f"D13 attempt {nn} s12"]
for ref in ("LK stride 8", "LK stride 12"):
    b = arms[ref]
    parts = []
    for c in M:
        dd = np.array([a[q][c] - b[q][c] for q in seqs])
        better = int((dd < 0).sum()) if c == "IDSW" else int((dd > 0).sum())
        parts.append(f"{c} {dd.mean():+.2f} (better on {better}/45)")
    print(f"vs {ref}: " + "; ".join(parts))
jobs = json.load(open(att + ".timing.json"))["jobs"]
lk = sum(j["lk_steps"] for j in jobs)
for key in ("masked_steps", "dropped_steps"):
    v = sum(j[key] for j in jobs)
    per = collections.defaultdict(lambda: [0, 0])
    for j in jobs:
        per[j["seq"]][0] += j[key]
        per[j["seq"]][1] += j["lk_steps"]
    sh = np.array([a / b for a, b in per.values()])
    print(f"{key} / carried track steps (all tracks, misses included): {v} / {lk} = {v / lk:.4f}; "
          "per-sequence quartiles " + " ".join(f"{x:.4f}" for x in np.percentile(sh, [25, 50, 75])))
bgf = sum(j["bg_frames"] for j in jobs)
print(f"frames with a background estimate (sum over jobs): {bgf}")
