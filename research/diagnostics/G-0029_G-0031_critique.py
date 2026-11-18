import csv, numpy as np, collections, sys
def load(p):
    rows=[r for r in csv.DictReader(open(p)) if r['schedule']=='stride12']
    return rows
C=load('results/d14_val_lkb.csv'); L=load('results/d14_val_lk12.csv')
print('rows',len(C),len(L), 'schedules', set(r['schedule'] for r in csv.DictReader(open('results/d14_val_lkb.csv'))))
kc={(r['seq'],r['phase']):r for r in C}; kl={(r['seq'],r['phase']):r for r in L}
print('keys equal', set(kc)==set(kl))
mism=sum(1 for k in kc if kc[k]['calls']!=kl[k]['calls'] or kc[k]['frames']!=kl[k]['frames'])
print('calls/frames mismatches', mism)
seqs=sorted(set(r['seq'] for r in C)); print('nseq',len(seqs))
def per(rows,m):
    d=collections.defaultdict(list)
    for r in rows: d[r['seq']].append(float(r[m]))
    return np.array([np.mean(d[s]) for s in seqs]), {s:len(d[s]) for s in seqs}
rng=np.random.default_rng(1)
vid=np.array([s.rsplit('_c',1)[0] for s in seqs]); uv=sorted(set(vid)); print('videos',len(uv))
for m in ['HOTA','DetA','AssA','MOTA','IDF1','IDSW']:
    c,_=per(C,m); l,_=per(L,m); d=c-l
    idx=np.random.default_rng(20261117).integers(0,45,size=(10000,45)); bm=d[idx].mean(1)
    # cluster bootstrap by video
    vi=[np.where(vid==v)[0] for v in uv]
    cb=[]
    r2=np.random.default_rng(7)
    for _ in range(10000):
        pick=r2.integers(0,len(uv),len(uv)); ii=np.concatenate([vi[p] for p in pick]); cb.append(d[ii].mean())
    cb=np.array(cb)
    print(f"{m}: C={c.mean():.3f} L={l.mean():.3f} mean d={d.mean():.4f} median d={np.median(d):.4f} pos={np.sum(d>0)} neg={np.sum(d<0)} zero={np.sum(d==0)} CI95=[{np.percentile(bm,2.5):.4f},{np.percentile(bm,97.5):.4f}] clusterCI95=[{np.percentile(cb,2.5):.4f},{np.percentile(cb,97.5):.4f}] min={d.min():.3f}({seqs[d.argmin()]}) max={d.max():.3f}({seqs[d.argmax()]})")
    if m in('MOTA','HOTA'):
        o=np.argsort(np.abs(d))[::-1][:5]; print('  top|d|', [(seqs[i],round(d[i],2),round(l[i],1)) for i in o])
        # leave-out top-3 contributors
        keep=np.argsort(d)[:-3]; print('  mean without top3 positive', d[keep].mean())
    if m=='MOTA':
        ratio_c=None
# relative MOTA: sequences with very negative MOTA
c,_=per(C,'MOTA'); l,_=per(L,'MOTA'); print('LK MOTA <0 seqs', np.sum(l<0), 'min', l.min())
# per-phase consistency for HOTA
for m in ['HOTA','MOTA','IDSW']:
    pd=[]
    for p in range(12):
        dd=[float(kc[(s,str(p))][m])-float(kl[(s,str(p))][m]) for s in seqs]; pd.append(np.mean(dd))
    print(m,'per-phase mean d', np.round(pd,3))
