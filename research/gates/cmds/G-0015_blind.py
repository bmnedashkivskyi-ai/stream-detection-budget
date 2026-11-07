import csv, numpy as np
from collections import defaultdict
rows = list(csv.DictReader(open("results/d7_val_gate.csv")))
s8 = defaultdict(dict); trig = defaultdict(list)
for r in rows:
    if r["schedule"] == "stride8":
        s8[r["seq"]].setdefault(int(r["phase"]), []).append(float(r["HOTA"]))
    elif r["schedule"] == "trigger":
        trig[r["seq"]].append(r)
BAD = -1000000000.0
seqs = sorted(set(s8) | set(trig))
ok = len(seqs) == 25
if ok:
    for s in seqs:
        if sorted(s8[s]) != list(range(8)) or any(len(v) != 1 for v in s8[s].values()) or len(trig[s]) != 1:
            ok = False; break
        t = trig[s][0]
        if int(t["calls"]) > 1 + (int(t["frames"]) - 1) // 12:
            ok = False; break
if not ok:
    print(repr(BAD))
else:
    d = np.array([float(trig[s][0]["HOTA"]) - np.mean([s8[s][p][0] for p in range(8)]) for s in seqs])
    idx = np.random.default_rng(20261106).integers(0, 25, size=(10000, 25))
    m = d[idx].mean(axis=1)
    print(repr(float(np.percentile(m, 2.5))))
