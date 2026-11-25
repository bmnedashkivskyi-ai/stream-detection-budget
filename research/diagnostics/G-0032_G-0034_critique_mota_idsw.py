# How much of the per-sequence MOTA difference is the IDSW difference alone? MOTA = 100*(1-(FN+FP+IDSW)/GT)
import csv, numpy as np, re
def pm(f,col):
    d={}
    for r in csv.DictReader(open("results/"+f)):
        if r["schedule"]=="stride12": d.setdefault(r["seq"],[]).append(float(r[col]))
    return {k:np.mean(v) for k,v in d.items()}
gt={}
for s in pm("d15_val_d10.csv","MOTA"):
    gt[s]=sum(1 for l in open(f"data/sportsmot/val/{s}/gt/gt.txt") if l.strip())
seqs=sorted(gt)
dm=np.array([pm("d15_val_lightb.csv","MOTA")[s]-pm("d15_val_d10.csv","MOTA")[s] for s in seqs])
di=np.array([pm("d15_val_lightb.csv","IDSW")[s]-pm("d15_val_d10.csv","IDSW")[s] for s in seqs])
g=np.array([gt[s] for s in seqs])
from_idsw=-100*di/g
print("mean dMOTA", dm.mean(), "mean MOTA change from IDSW alone", from_idsw.mean(), "share", from_idsw.mean()/dm.mean())
print("mean dMOTA excluding IDSW term (FN+FP part)", (dm-from_idsw).mean())
print("GT boxes per seq: min", g.min(), "median", np.median(g))
