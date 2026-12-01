"""Per-sequence HOTA difference, D10 at stride 12 (12-phase mean) minus LK at stride 4 (4-phase
mean), on the 25 DanceTrack val sequences (the data of G-0045). Stdlib only.
Usage: python3 paper/make_fig1.py > paper/fig1_g0045_hota.csv"""
import csv
import sys
from collections import defaultdict


def means(path, sched):
    d = defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r["schedule"] == sched:
            d[r["seq"]].append(float(r["HOTA"]))
    return {s: sum(v) / len(v) for s, v in d.items()}


c = means("results/d19_val_d10.csv", "stride12")
b = means("results/d19_val_lk4.csv", "stride4")
w = csv.writer(sys.stdout, lineterminator="\n")
w.writerow(["rank", "seq", "hota_diff"])
for i, (s, v) in enumerate(sorted(((s, c[s] - b[s]) for s in c), key=lambda x: x[1]), 1):
    w.writerow([i, s, f"{v:.3f}"])
