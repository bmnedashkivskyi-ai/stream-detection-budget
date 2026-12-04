import csv, numpy as np, sys
from collections import defaultdict
R=list(csv.DictReader(open(sys.argv[1])))
for r in R:
    for k in ['frames','calls','light_frames','repeat']: r[k]=int(r[k])
    for k in ['decode_ms','det_ms','track_ms','e2e_ms_per_frame']: r[k]=float(r[k])
arms=sorted({r['arm'] for r in R}); seqs=sorted({r['seq'] for r in R})
print("n seqs",len(seqs),{a:sum(r['arm']==a for r in R) for a in arms})
def med(f,arm):
    return np.array([np.median([f(r) for r in R if r['seq']==q and r['arm']==arm]) for q in seqs])
idx=np.random.default_rng(20261203).integers(0,20,size=(10000,20))
def rep(name,f):
    d=med(f,'d10_s12')-med(f,'lk_s8'); m=d[idx].mean(1)
    print(f"{name}: mean {d.mean():.3f} min {d.min():.3f} max {d.max():.3f} n<0 {(d<0).sum()} CI [{np.percentile(m,2.5):.3f},{np.percentile(m,97.5):.3f}]")
    return d
rep("e2e",lambda r:r['e2e_ms_per_frame'])
rep("e2e recomputed",lambda r:(r['decode_ms']+r['det_ms']+r['track_ms'])/r['frames'])
rep("no decode",lambda r:(r['det_ms']+r['track_ms'])/r['frames'])
rep("det only",lambda r:r['det_ms']/r['frames'])
rep("decode only",lambda r:r['decode_ms']/r['frames'])
rep("track only",lambda r:r['track_ms']/r['frames'])
for a in arms:
    rr=[r for r in R if r['arm']==a]
    print(a, "dec/f %.2f det/f %.2f trk/f %.2f e2e %.2f"%(tuple(np.mean([r[k]/r["frames"] for r in rr]) for k in ["decode_ms","det_ms","track_ms"]) + (np.mean([r["e2e_ms_per_frame"] for r in rr]),)),
          "calls",sum(r['calls'] for r in rr if r['repeat']==1),"light",sum(r['light_frames'] for r in rr if r['repeat']==1),"frames",sum(r['frames'] for r in rr if r['repeat']==1))
for a in ['d10_s12','lk_s8']:
    rngs=[np.ptp([r['e2e_ms_per_frame'] for r in R if r['seq']==q and r['arm']==a]) for q in seqs]
    print(a,"repeat range max %.3f mean %.3f"%(max(rngs),np.mean(rngs)), "by repeat",[round(np.mean([r['e2e_ms_per_frame'] for r in R if r['arm']==a and r['repeat']==k]),3) for k in (1,2,3)])
s1=[r for r in R if r['arm']=='lk_s1']
print("heavy det ms/call (lk_s1) %.2f, dec ms/call %.2f"%(np.mean([r['det_ms']/r['calls'] for r in s1]),np.mean([r['decode_ms']/r['calls'] for r in s1])))
# per-seq worst-case: all 9 pairings min d10 vs max lk
w=[min(r['e2e_ms_per_frame'] for r in R if r['seq']==q and r['arm']=='d10_s12')-max(r['e2e_ms_per_frame'] for r in R if r['seq']==q and r['arm']=='lk_s8') for q in seqs]
print("min over seqs of (min d10 - max lk8): %.3f"%min(w))
