import csv, sys, numpy as np
from collections import defaultdict
def load(p):
    d=defaultdict(dict)
    for r in csv.DictReader(open(p)):
        if r['schedule']!='stride12': continue
        d[r['seq']][int(r['phase'])]={k:float(r[k]) for k in ['calls','frames','HOTA','DetA','AssA','MOTA','IDF1','IDSW']}
    return d
C=load(sys.argv[1]); B=load(sys.argv[2])
seqs=sorted(C); assert seqs==sorted(B)
print('nseq',len(seqs), 'phases', {s:len(C[s]) for s in seqs}=={s:12 for s in seqs}, {s:len(B[s]) for s in seqs}=={s:12 for s in seqs})
# calls/frames identical?
print('calls identical', all(C[s][p]['calls']==B[s][p]['calls'] and C[s][p]['frames']==B[s][p]['frames'] for s in seqs for p in range(12)))
rng=np.random.default_rng(20261125)
for m in ['HOTA','DetA','AssA','MOTA','IDF1','IDSW']:
    d=np.array([np.mean([C[s][p][m] for p in range(12)])-np.mean([B[s][p][m] for p in range(12)]) for s in seqs])
    bs=np.array([d[rng.integers(0,len(d),len(d))].mean() for _ in range(10000)])
    sd=d.std(ddof=1); t=d.mean()/(sd/np.sqrt(len(d)))
    # phase-level: paired by phase, per-phase mean over seqs
    ph=np.array([np.mean([C[s][p][m]-B[s][p][m] for s in seqs]) for p in range(12)])
    print(f"{m}: mean {d.mean():.4f} per-seq {np.round(d,3).tolist()} pos {int((d>0).sum())}/{len(d)} boot95 [{np.percentile(bs,2.5):.3f},{np.percentile(bs,97.5):.3f}] t {t:.2f} sd {sd:.3f} | per-phase means min {ph.min():.3f} max {ph.max():.3f} pos {int((ph>0).sum())}/12")
    # leave-one-out
    loo=[np.delete(d,i).mean() for i in range(len(d))]
    print('   LOO min/max', round(min(loo),4), round(max(loo),4))
