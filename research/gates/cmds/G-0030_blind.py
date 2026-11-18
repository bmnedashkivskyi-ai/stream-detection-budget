import csv, numpy as np
from collections import defaultdict
COL="MOTA"; SENT=-1000000000.0
def load(p):
    d=defaultdict(dict)
    for r in csv.DictReader(open(p)):
        if r['schedule']!='stride12': continue
        ph=int(r['phase']); 
        if ph in d[r['seq']]: return None
        d[r['seq']][ph]=float(r[COL])
    return d
def main():
    a=load('results/d14_val_lkb.csv'); b=load('results/d14_val_lk12.csv')
    if a is None or b is None: return SENT
    for x in (a,b):
        if len(x)!=45 or any(sorted(v)!=list(range(12)) for v in x.values()): return SENT
    if set(a)!=set(b): return SENT
    seqs=sorted(a)
    d=np.array([np.mean([a[s][p] for p in range(12)])-np.mean([b[s][p] for p in range(12)]) for s in seqs])
    return d.mean()

v=main()
print(repr(float(v)))
