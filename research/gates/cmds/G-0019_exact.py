"""G-0019 in exact rational arithmetic (IDSW are integer counts), printed as the nearest double.

Written after sdb.gate_stats G-0019 (np.mean, pairwise summation) gave -3.742592592592593 and the
blind recompute (plain left-to-right sums) gave -3.7425925925925925: the two differ by one ulp from
summation order only. This script removes the rounding; Ruling 2026-11-12 "G-0019 own and blind
values differ by one ulp". Run: .venv/bin/python research/gates/cmds/G-0019_exact.py
"""
import csv
from collections import defaultdict
from fractions import Fraction


def load(path, schedule):
    d = defaultdict(dict)
    for r in csv.DictReader(open(path, newline="")):
        if r["schedule"] == schedule:
            d[r["seq"]][int(r["phase"])] = int(r["IDSW"])
    return d


cand = load("results/d10_val_gate.csv", "stride12")
lk = load("results/d10_val_lk.csv", "stride8")
ok = (len(cand) == 45 and sorted(cand) == sorted(lk)
      and all(sorted(cand[q]) == list(range(12)) for q in cand)
      and all(sorted(lk[q]) == list(range(8)) for q in lk))
if not ok:
    print(1000000000.0)
else:
    v = sum(Fraction(sum(cand[q].values()), 12) - Fraction(sum(lk[q].values()), 8)
            for q in sorted(cand)) / 45
    print(f"exact {v}")
    print(repr(float(v)))
