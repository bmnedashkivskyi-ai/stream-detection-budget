# Copied verbatim from the G-0047/G-0048 results critic (fresh subagent, 2026-12-02); run: .venv/bin/python research/diagnostics/G-0047_G-0048_critique.py
import csv, numpy as np, json, sys
R='/home/consul/prjs/stream-detection-budget/'
def load(f, sch):
    d={}
    for r in csv.DictReader(open(R+f)):
        if r['schedule']==sch: d.setdefault(r['seq'],[]).append(r)
    return d
C=load('results/d20_train2_d10.csv','stride12'); B=load('results/d20_train2_lk8.csv','stride8')
seqs=sorted(C); assert seqs==sorted(B)
print('nseq',len(seqs), {len(v) for v in C.values()}, {len(v) for v in B.values()})
dev=['dancetrack0006','dancetrack0008','dancetrack0012','dancetrack0032','dancetrack0051']
import os
train1=sorted(os.listdir(R+'data/dancetrack/train1')); val=sorted(os.listdir(R+'data/dancetrack/val'))
print('dev∩gate',len(set(dev)&set(seqs)),'train1∩gate',len(set(train1)&set(seqs)),'val∩gate',len(set(val)&set(seqs)))
def pm(D,k): return np.array([np.mean([float(r[k]) for r in D[s]]) for s in seqs])
rng0=np.random.default_rng(1)
for k in ['HOTA','DetA','AssA','MOTA','IDF1','IDSW','calls']:
    d=pm(C,k)-pm(B,k)
    idx=np.random.default_rng(20261202).integers(0,20,size=(10000,20)); m=d[idx].mean(1)
    se=d.std(ddof=1)/np.sqrt(20)
    print(f"{k}: mean {d.mean():.3f} CI [{np.percentile(m,2.5):.3f},{np.percentile(m,97.5):.3f}] t-lo {d.mean()-2.093*se:.3f} neg {int((d<0).sum())}/20 min {d.min():.3f} max {d.max():.3f}")
    if k=='HOTA':
        loo=[]
        for i in range(20):
            dd=np.delete(d,i); ii=np.random.default_rng(20261202).integers(0,19,size=(10000,19)); loo.append(np.percentile(dd[ii].mean(1),2.5))
        print('  LOO min lower',min(loo)); print('  per-seq', np.round(d,2).tolist())
        # seed sensitivity
        print('  lower over 20 seeds', min(np.percentile(d[np.random.default_rng(s).integers(0,20,(10000,20))].mean(1),2.5) for s in range(20)))
        # phase variance: per-phase-rows spread
        cs=np.array([[float(r['HOTA']) for r in sorted(C[s],key=lambda r:int(r['phase']))] for s in seqs]); bs=np.array([[float(r['HOTA']) for r in sorted(B[s],key=lambda r:int(r['phase']))] for s in seqs])
        print('  per-phase mean-diff range: C phases',cs.mean(0).min()-bs.mean(),cs.mean(0).max()-bs.mean(),' B phases',cs.mean()-bs.mean(0).max(),cs.mean()-bs.mean(0).min())
    if k=='IDSW':
        print('  rel IDSW', (pm(C,k).sum()/pm(B,k).sum()))
print('calls C',pm(C,'calls').sum(),'B',pm(B,'calls').sum(),'frames',pm(C,'frames').sum(), 'ratio', pm(C,'calls').sum()/pm(B,'calls').sum())
t=json.load(open(R+'results/d20_train2_d10.csv.timing.json'))
jobs=t['jobs']; print('timing keys',list(t.keys()),'njobs',len(jobs)); 
lf=sum(j['light_frames'] for j in jobs)/12; print('light frames per pass-mean',lf)
print('flow_ms_mean mean',np.mean([j['flow_ms_mean'] for j in jobs]))
print('snap_vetoed/snap_pairs',sum(j['snap_vetoed'] for j in jobs)/sum(j['snap_pairs'] for j in jobs))
