import csv, json, numpy as np, collections, sys
def load(p):
    return list(csv.DictReader(open(p)))
def per(rows, sch, col='HOTA'):
    d=collections.defaultdict(list)
    for r in rows:
        if r['schedule']==sch: d[r['seq']].append(float(r[col]))
    return {k:np.mean(v) for k,v in d.items()}, {k:len(v) for k,v in d.items()}
v9=load('results/d9_val_gate.csv'); v7=load('results/d7_val_gate.csv')
d9=load('results/d9_dev_attempt01.csv'); d8=load('results/d8_dev_base.csv')
print('schedules d9val',collections.Counter(r['schedule'] for r in v9))
print('schedules d7val',collections.Counter(r['schedule'] for r in v7))
print('config_sha d9val', set(r['config_sha256'] for r in v9), 'd7', set(r['config_sha256'] for r in v7))
dev=set(r['seq'] for r in d9); gate=set(r['seq'] for r in v9)
print('dev n',len(dev),'gate n',len(gate),'intersect',len(dev&gate), 'dev-base same seqs', set(r['seq'] for r in d8)==dev)
def ci(A,B,seed=20261107):
    seqs=sorted(A); d=np.array([A[s]-B[s] for s in seqs]); n=len(d)
    idx=np.random.default_rng(seed).integers(0,n,size=(10000,n)); m=d[idx].mean(axis=1)
    return d, d.mean(), np.percentile(m,2.5), np.percentile(m,97.5)
for col in ['HOTA','DetA','AssA','IDSW','MOTA','IDF1']:
    T,_=per(v9,'stride12',col); S8,_=per(v7,'stride8',col); S12,_=per(v7,'stride12',col)
    d,mn,lo,hi=ci(T,S8); d2,mn2,lo2,hi2=ci(T,S12)
    print(f'val {col}: T mean {np.mean(list(T.values())):.3f} S8 {np.mean(list(S8.values())):.3f} S12 {np.mean(list(S12.values())):.3f} | T-S8 mean {mn:.3f} CI [{lo:.3f},{hi:.3f}] | T-S12 mean {mn2:.3f} CI [{lo2:.3f},{hi2:.3f}]')
T,_=per(v9,'stride12'); S8,_=per(v7,'stride8')
d,mn,lo,hi=ci(T,S8)
print('per-seq d sorted', np.round(np.sort(d),2)); print('n neg', (d<0).sum(), 'sd', d.std(ddof=1))
# seed sensitivity
los=[ci(T,S8,s)[2] for s in range(200)]
print('seed sens lo: min %.3f max %.3f frac<=-1 %.3f'%(min(los),max(los),np.mean(np.array(los)<=-1)))
# t-interval
from math import sqrt
print('t-ish lower', mn-2.064*d.std(ddof=1)/sqrt(len(d)))
# leave-one-out
loo=[]
seqs=sorted(T)
for s in seqs:
    T2={k:v for k,v in T.items() if k!=s}; loo.append((ci(T2,{k:S8[k] for k in T2})[2],s))
loo.sort(); print('LOO lo min/max', loo[0], loo[-1], 'n LOO fail', sum(l<=-1 for l,_ in loo))
# dev
Td,_=per(d9,'stride12'); S8d,_=per(d8,'stride8'); S12d,_=per(d8,'stride12')
print('dev T-S8', ci(Td,S8d)[1:], 'dev T-S12', ci(Td,S12d)[1:])
# calls/frames check
c9={(r['seq']):(r['frames']) for r in v9}; c7={(r['seq']):(r['frames']) for r in v7 if r['schedule']=='stride8'}
print('frames equal', c9==c7)
calls12=sum(int(r['calls']) for r in v9 if r['schedule']=='stride12')/12; calls8=sum(int(r['calls']) for r in v7 if r['schedule']=='stride8')/8
print('mean calls per phase-set total: s12',calls12,'s8',calls8, 'ratio',calls12/calls8)
# phase variance
ph=collections.defaultdict(list)
for r in v9: ph[int(r['phase'])].append(float(r['HOTA']))
print('per-phase val T mean', {k:round(np.mean(v),2) for k,v in sorted(ph.items())})
