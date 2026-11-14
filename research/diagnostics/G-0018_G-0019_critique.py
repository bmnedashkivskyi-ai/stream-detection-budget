# Copied verbatim from the G-0018/G-0019 results critic (fresh subagent, 2026-11-12); run: .venv/bin/python research/diagnostics/G-0018_G-0019_critique.py
import numpy as np, csv, re
from collections import defaultdict
from scipy import stats
R = "/home/consul/prjs/stream-detection-budget/results/"
cols = ["HOTA","DetA","AssA","MOTA","IDF1","IDSW","calls","frames"]
def load(f, sched):
    rows = [r for r in csv.DictReader(open(R+f)) if r["schedule"] == sched]
    by = defaultdict(list)
    for r in rows: by[r["seq"]].append(r)
    seqs = sorted(by)
    M = {c: np.array([np.mean([float(r[c]) for r in by[s]]) for s in seqs]) for c in cols}
    ph = {s: sorted(int(r["phase"]) for r in by[s]) for s in seqs}
    return seqs, M, by, ph
def boot(d, seed=20261110, B=10000):
    idx = np.random.default_rng(seed).integers(0, len(d), size=(B, len(d)))
    m = d[idx].mean(axis=1); return np.percentile(m, 2.5), np.percentile(m, 97.5)
def tl(d): return d.mean() - stats.t.ppf(0.975, len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
sg, G, byg, phg = load("d10_val_gate.csv", "stride12"); sl, L, byl, phl = load("d10_val_lk.csv", "stride8")
assert sg == sl
print("n", len(sg), "phases ok", all(p == list(range(12)) for p in phg.values()), all(p == list(range(8)) for p in phl.values()))
for c in cols[:7]:
    d = G[c]-L[c]; lo, hi = boot(d)
    print(f"{c}: cand {G[c].mean():.3f} lk {L[c].mean():.3f} diff {d.mean():.4f} boot95 [{lo:.4f},{hi:.4f}] t-lower {tl(d):.4f} n<0 {np.sum(d<0)}")
d = G["HOTA"]-L["HOTA"]
print("G-0018", boot(d)[0])
loo = [boot(np.delete(d, i))[0] for i in range(len(d))]
print("LOO boot min", min(loo), sg[int(np.argmin(loo))])
lows = [boot(d, seed=s)[0] for s in range(200)]
print("boot lower 200 seeds min %.4f max %.4f" % (min(lows), max(lows)))
di = G["IDSW"]-L["IDSW"]
print("IDSW diff", di.mean(), "boot", boot(di), "t-upper", di.mean()+stats.t.ppf(0.975,44)*di.std(ddof=1)/np.sqrt(45), "n cand higher", np.sum(di>0))
print("IDSW rel: cand mean", G["IDSW"].mean(), "lk", L["IDSW"].mean())
fr = G["frames"]
print("IDSW/1000fr diff", (di/fr*1000).mean(), "boot", boot(di/fr*1000))
print("frame-weighted HOTA diff", (d*fr).sum()/fr.sum())
print("phase sd HOTA cand", np.mean([np.std([float(r['HOTA']) for r in byg[s]], ddof=1) for s in sg]), "lk", np.mean([np.std([float(r['HOTA']) for r in byl[s]], ddof=1) for s in sl]))
print("calls total cand", G["calls"].sum(), "lk", L["calls"].sum(), "ratio", G["calls"].sum()/L["calls"].sum())
print("MOTA cand mean", G["MOTA"].mean(), "min", G["MOTA"].min(), "lk min", L["MOTA"].min(), "n seq MOTA<0 cand", np.sum(G["MOTA"]<0), "lk", np.sum(L["MOTA"]<0))
print("HOTA cand range", G["HOTA"].min(), G["HOTA"].max(), "lk", L["HOTA"].min(), L["HOTA"].max())
vid = np.array([re.sub(r"_c\d+$","",s) for s in sg]); V = np.unique(vid)
for v in V: print("  ", v, (vid==v).sum(), round(d[vid==v].mean(),3), round(di[vid==v].mean(),2))
r = np.random.default_rng(20261110); ms=[]; msi=[]
for _ in range(10000):
    pk = r.integers(0, len(V), len(V)); a = np.concatenate([d[vid==V[k]] for k in pk]); b = np.concatenate([di[vid==V[k]] for k in pk]); ms.append(a.mean()); msi.append(b.mean())
print("video-cluster boot HOTA lower", np.percentile(ms,2.5), "IDSW upper", np.percentile(msi,97.5))
# dev
_, dG, _, _ = load("d10_dev_attempt01.csv","stride12"); _, dL, _, _ = load("d10_dev_base.csv","stride8"); _, dL12, _, _ = load("d10_dev_base.csv","stride12"); _, d9, _, _ = load("d10_dev_d9ref.csv","stride12")
dd = dG["HOTA"]-dL["HOTA"]
print("dev HOTA diff", dd.mean(), "boot", boot(dd)[0], "t", tl(dd), "IDSW diff", (dG["IDSW"]-dL["IDSW"]).mean(), "MOTA diff", (dG["MOTA"]-dL["MOTA"]).mean(), "DetA", (dG["DetA"]-dL["DetA"]).mean(), "AssA", (dG["AssA"]-dL["AssA"]).mean())
print("dev cand-LK12 HOTA", (dG["HOTA"]-dL12["HOTA"]).mean(), "IDSW", (dG["IDSW"]-dL12["IDSW"]).mean())
print("dev cand-D9 HOTA", (dG["HOTA"]-d9["HOTA"]).mean(), "IDSW", (dG["IDSW"]-d9["IDSW"]).mean(), "MOTA", (dG["MOTA"]-d9["MOTA"]).mean())
print("dev LK12-LK8 HOTA", (dL12["HOTA"]-dL["HOTA"]).mean(), "IDSW", (dL12["IDSW"]-dL["IDSW"]).mean())
print("dev LK8 mean HOTA", dL["HOTA"].mean(), "MOTA", dL["MOTA"].mean())
