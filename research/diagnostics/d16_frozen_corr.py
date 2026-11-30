"""D16 dev diagnostic (exploratory): per sequence, the share of attempt 02 tracker updates not taken
(sot_kept / sot_updates) against the 12-phase mean IDSW change from attempt 01 to 02; Pearson r over
the 45 sequences, pooled share, per-sequence lines. Written by the D16 claim auditor (copied verbatim
below this docstring). Usage: .venv/bin/python research/diagnostics/d16_frozen_corr.py"""
import csv, json, sys
from collections import defaultdict
import numpy as np
def idsw(p):
    by=defaultdict(list)
    for r in csv.DictReader(open(p)):
        if r["schedule"]=="stride12": by[r["seq"]].append(float(r["IDSW"]))
    return {s:np.mean(v) for s,v in by.items()}
def frozen(p):
    u=defaultdict(int);k=defaultdict(int)
    for j in json.load(open(p+".timing.json"))["jobs"]:
        u[j["seq"]]+=j["sot_updates"];k[j["seq"]]+=j["sot_kept"]
    return {s:k[s]/u[s] for s in u}
b=idsw("results/d15_dev_d10.csv");a1=idsw("results/d16_dev_attempt01.csv");a2=idsw("results/d16_dev_attempt02.csv")
f=frozen("results/d16_dev_attempt02.csv")
S=sorted(b)
x=np.array([f[s] for s in S]);y=np.array([a2[s]-a1[s] for s in S])
print("r(frozen share, IDSW02-IDSW01) =",np.corrcoef(x,y)[0,1])
# pooled frozen share
tot=json.load(open("results/d16_dev_attempt02.csv.timing.json"))["jobs"]
print("pooled", sum(j["sot_kept"] for j in tot)/sum(j["sot_updates"] for j in tot))
for s in sorted(S,key=lambda s:-f[s]):
    print(f"{s} frozen {f[s]:.3f} d(02-01) {a2[s]-a1[s]:+.2f} d(02-base) {a2[s]-b[s]:+.2f}")
