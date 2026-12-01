import csv, os, numpy as np
BAD = 1000000000.0
SEQS = sorted(os.listdir("data/dancetrack/val"))
def load(path, sched, n, col):
    rows = {}
    for r in csv.DictReader(open(path)):
        if r["schedule"] != sched: continue
        rows.setdefault(r["seq"], []).append((int(r["phase"]), float(r[col])))
    if sorted(rows) != SEQS or len(SEQS) != 25: return None
    out = []
    for s in SEQS:
        if sorted(p for p, _ in rows[s]) != list(range(n)): return None
        out.append(np.mean([v for _, v in rows[s]]))
    return np.array(out)
C = load("results/d19_val_d10.csv", "stride12", 12, "IDSW")
B = load("results/d19_val_lk4.csv", "stride4", 4, "IDSW")
if C is None or B is None:
    print(BAD)
else:
    d = C - B
    print(repr(float(d.mean())))
