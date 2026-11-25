import csv, json, sys, re, os
import numpy as np
R = "results/"
def load(f):
    rows = list(csv.DictReader(open(R+f)))
    return [r for r in rows if r["schedule"]=="stride12"]
def permeans(rows, col):
    d = {}
    for r in rows: d.setdefault(r["seq"], []).append(float(r[col]))
    assert all(len(v)==12 for v in d.values())
    return {k: np.mean(v) for k,v in d.items()}
def vid(s): return re.sub(r"_c\d+$","",s)
def boot(d, seed=20261124, B=10000):
    idx = np.random.default_rng(seed).integers(0,len(d),size=(B,len(d)))
    m = d[idx].mean(axis=1); return np.percentile(m,2.5), np.percentile(m,97.5)
def cluster_boot(d, seqs, seed=1, B=10000):
    v = np.array([vid(s) for s in seqs]); uv = sorted(set(v))
    groups = [d[v==u] for u in uv]
    rng = np.random.default_rng(seed); ms=[]
    for _ in range(B):
        pick = rng.integers(0,len(uv),len(uv))
        cat = np.concatenate([groups[i] for i in pick]); ms.append(cat.mean())
    return np.percentile(ms,2.5), np.percentile(ms,97.5)
def compare(fc, fb, label):
    C, Bb = load(fc), load(fb)
    print(f"### {label}: {fc} - {fb}")
    # pairing check: calls & frames equal per (seq,phase)
    kc = {(r["seq"],r["phase"]):(r["calls"],r["frames"]) for r in C}
    kb = {(r["seq"],r["phase"]):(r["calls"],r["frames"]) for r in Bb}
    print("rows", len(kc), len(kb), "keysets equal", kc.keys()==kb.keys(), "calls/frames mismatches", sum(kc[k]!=kb[k] for k in kc))
    print("n seqs", len({k[0] for k in kc}), "n source videos", len({vid(k[0]) for k in kc}))
    for col in ["HOTA","DetA","AssA","MOTA","IDF1","IDSW"]:
        c, b = permeans(C,col), permeans(Bb,col)
        seqs = sorted(c); d = np.array([c[s]-b[s] for s in seqs])
        lo,hi = boot(d); clo,chi = cluster_boot(d,seqs)
        print(f"{col}: mean {d.mean():.4f} median {np.median(d):.4f} sd {d.std(ddof=1):.4f} pos {int((d>0).sum())} neg {int((d<0).sum())} zero {int((d==0).sum())} "
              f"boot95 [{lo:.4f},{hi:.4f}] videoclust95 [{clo:.4f},{chi:.4f}] armB_mean {np.mean(list(b.values())):.3f}")
        if col in ("MOTA","IDSW","HOTA"):
            # leave-one-video-out sign stability
            v = np.array([vid(s) for s in seqs])
            loo = [d[v!=u].mean() for u in sorted(set(v))]
            print(f"   LOVO mean range [{min(loo):.4f},{max(loo):.4f}]")
            # top contributors
            o = np.argsort(np.abs(d))[::-1][:3]
            print("   top |d|:", [(seqs[i], round(float(d[i]),3)) for i in o])
    # per-phase noise of arm difference: sd of the across-seq mean diff over phases
    for col in ["HOTA","MOTA","IDSW"]:
        pc = {(r["seq"],int(r["phase"])):float(r[col]) for r in C}
        pb = {(r["seq"],int(r["phase"])):float(r[col]) for r in Bb}
        seqs = sorted({k[0] for k in pc})
        per = [np.mean([pc[(s,p)]-pb[(s,p)] for s in seqs]) for p in range(12)]
        print(f"{col} per-phase mean diff: min {min(per):.4f} max {max(per):.4f} n_pos {sum(x>0 for x in per)}/12")
    return
def counters(f):
    t = json.load(open(R+f+".timing.json"))["jobs"]
    t = [j for j in t if j["schedule"]=="stride12"]
    s = lambda k: sum(j.get(k,0) for j in t)
    out = {k:s(k) for k in ["snap_pairs","snap_vetoed","lk_steps","masked_steps","dropped_steps","frames"]}
    if out["lk_steps"]: out["masked_share"]=out["masked_steps"]/out["lk_steps"]; out["dropped_share"]=out["dropped_steps"]/out["lk_steps"]
    out["flow_ms_mean_avg"]=np.mean([j["flow_ms_mean"] for j in t])
    return out
compare("d15_val_lightb.csv","d15_val_d10.csv","VAL gate")
compare("d15_dev_attempt01.csv","d15_dev_d10.csv","DEV pin")
# d15_val_d10 vs d10_val_gate equality
a = {(r["seq"],r["phase"]):[r[c] for c in ["calls","frames","HOTA","DetA","AssA","MOTA","IDF1","IDSW"]] for r in load("d15_val_d10.csv")}
b = {(r["seq"],r["phase"]):[r[c] for c in ["calls","frames","HOTA","DetA","AssA","MOTA","IDF1","IDSW"]] for r in load("d10_val_gate.csv")}
print("d15_val_d10 vs d10_val_gate: keys equal", a.keys()==b.keys(), "differing rows", sum(a[k]!=b[k] for k in a))
# disjointness
tr = set(os.listdir("data/sportsmot/train")); va = set(os.listdir("data/sportsmot/val"))
print("dir counts", len(tr), len(va), "seq intersect", len(tr&va), "video intersect", len({vid(s) for s in tr}&{vid(s) for s in va}))
dvs = {r["seq"] for r in load("d15_dev_attempt01.csv")} | {r["seq"] for r in load("d15_dev_d10.csv")}
gvs = {r["seq"] for r in load("d15_val_lightb.csv")} | {r["seq"] for r in load("d15_val_d10.csv")}
print("csv seq intersect", len(dvs&gvs), "csv video intersect", len({vid(s) for s in dvs}&{vid(s) for s in gvs}), "dev csv seqs ⊆ train dirs", dvs<=tr, "gate csv seqs ⊆ val dirs", gvs<=va)
# dets hash equality between arms
for x,y in [("d15_val_lightb","d15_val_d10"),("d15_dev_attempt01","d15_dev_d10")]:
    mx, my = json.load(open(R+x+".csv.meta.json")), json.load(open(R+y+".csv.meta.json"))
    print(x,y,"dets_sha equal", mx["dets_sha256"]==my["dets_sha256"], "light_dets_sha equal", mx["light_dets_sha256"]==my["light_dets_sha256"], "commits", mx["git_commit"][:7], my["git_commit"][:7], "dirty", mx["git_dirty"], my["git_dirty"])
for f in ["d15_val_lightb.csv","d15_val_d10.csv","d15_dev_attempt01.csv","d15_dev_d10.csv"]:
    print(f, {k:(round(v,4) if isinstance(v,float) else v) for k,v in counters(f).items()})
