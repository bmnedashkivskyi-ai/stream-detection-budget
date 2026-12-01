import csv, json, os, sys
from collections import defaultdict
import numpy as np

os.chdir("/home/consul/prjs/stream-detection-budget")
M = ["HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW", "calls"]


def load(p, sched):
    d = defaultdict(dict)
    for r in csv.DictReader(open(p)):
        if r["schedule"] == sched:
            d[r["seq"]][int(r["phase"])] = {m: float(r[m]) for m in M} | {"frames": int(r["frames"])}
    return d


C = load("results/d19_val_d10.csv", "stride12")
B = load("results/d19_val_lk4.csv", "stride4")
seqs = sorted(os.listdir("data/dancetrack/val"))
assert sorted(C) == seqs == sorted(B), "seq mismatch"
print("n seqs", len(seqs), "phases C", {len(C[s]) for s in seqs}, "phases B", {len(B[s]) for s in seqs})


def pm(D, m):
    return np.array([np.mean([D[s][p][m] for p in sorted(D[s])]) for s in seqs])


def boot(d, seed=20261125, n=10000):
    rng = np.random.default_rng(seed)
    means = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def tci(d):
    from math import sqrt
    # t_{0.975, 24} = 2.0639
    se = d.std(ddof=1) / sqrt(len(d))
    return d.mean() - 2.0639 * se, d.mean() + 2.0639 * se


print("\n== per-metric D10s12 - LKs4, per-seq phase means ==")
for m in M:
    c, b = pm(C, m), pm(B, m)
    d = c - b
    lo, hi = boot(d)
    tl, th = tci(d)
    print(f"{m:5s} C={c.mean():8.3f} B={b.mean():8.3f} diff={d.mean():+8.3f} boot95=[{lo:+.3f},{hi:+.3f}] t95=[{tl:+.3f},{th:+.3f}] neg={int((d<0).sum())} pos={int((d>0).sum())}")

dH = pm(C, "HOTA") - pm(B, "HOTA")
print("\nG-0045 recompute (2.5th pct):", repr(boot(dH)[0]))
dI = pm(C, "IDSW") - pm(B, "IDSW")
print("G-0046 recompute (mean):", repr(dI.mean()))

# seed robustness for G-0045
lows = [boot(dH, seed=s, n=10000)[0] for s in range(200)]
print("G-0045 lower bound over 200 seeds: min %.4f max %.4f" % (min(lows), max(lows)))
# best leave-one-out for G-0045 (max lower bound)
loo = [(boot(np.delete(dH, i))[0], seqs[i]) for i in range(25)]
print("G-0045 LOO best lower bound:", max(loo))
# upper bound of HOTA CI and the number needed
print("HOTA per-seq diffs sorted:", np.round(np.sort(dH), 2))

# IDSW robustness
loo_i = [(np.delete(dI, i).mean(), seqs[i]) for i in range(25)]
print("G-0046 LOO worst mean:", max(loo_i))
print("IDSW per-seq diffs sorted:", np.round(np.sort(dI), 1))
print("IDSW relative: C/B mean ratio %.3f" % (pm(C, "IDSW").mean() / pm(B, "IDSW").mean()))
iU = boot(dI)[1]
print("G-0046 bootstrap upper 97.5:", iU)

# phase variance (within-arm noise from phase)
for name, D in (("D10s12", C), ("LKs4", B)):
    sd = np.array([np.std([D[s][p]["HOTA"] for p in D[s]], ddof=1) for s in seqs])
    sdI = np.array([np.std([D[s][p]["IDSW"] for p in D[s]], ddof=1) for s in seqs])
    print(f"{name}: mean within-seq phase SD HOTA {sd.mean():.3f}, IDSW {sdI.mean():.2f}")

# phase-pairing check: per-phase arm-level means
print("D10 per-phase mean HOTA:", np.round([np.mean([C[s][p]['HOTA'] for s in seqs]) for p in range(12)], 2))
print("LK4 per-phase mean HOTA:", np.round([np.mean([B[s][p]['HOTA'] for s in seqs]) for p in range(4)], 2))

# Normalised IDSW: per-seq IDSW / (DetA)? use IDSW per call-normalised not meaningful; IDSW vs DetA corr
dD = pm(C, "DetA") - pm(B, "DetA")
print("corr(dIDSW, dDetA) = %.3f" % np.corrcoef(dI, dD)[0, 1])

# calls and detector time
tim = json.load(open("results/d19_val_d10.csv.timing.json"))
lf = {(j["seq"], j["phase"]): j["light_frames"] for j in tim["jobs"] if j["schedule"] == "stride12"}
bad = [(s, p) for s in seqs for p in C[s] if lf[(s, p)] != C[s][p]["frames"] - C[s][p]["calls"]]
print("light_frames != frames - calls:", len(bad), "jobs:", len(lf))
E = {s: float(np.load(f"runs/dets/val/{s}.npz")["ms_per_frame"][1:].mean()) for s in seqs}
L = {s: float(np.load(f"runs/dets_light/val/{s}.npz")["ms_per_frame"][1:].mean()) for s in seqs}
tC = np.array([np.mean([(C[s][p]["calls"] * E[s] + lf[(s, p)] * L[s]) / C[s][p]["frames"] for p in C[s]]) for s in seqs])
tB = np.array([np.mean([B[s][p]["calls"] * E[s] / B[s][p]["frames"] for p in B[s]]) for s in seqs])
print(f"detector ms/frame DanceTrack val: D10s12 {tC.mean():.3f}, LKs4 {tB.mean():.3f}, ratio {tC.mean()/tB.mean():.3f}")
print(f"mean E {np.mean(list(E.values())):.2f} ms, mean L {np.mean(list(L.values())):.2f} ms, L/E {np.mean(list(L.values()))/np.mean(list(E.values())):.3f}")
print(f"calls/frame: D10 {np.mean([C[s][p]['calls']/C[s][p]['frames'] for s in seqs for p in C[s]]):.4f}, LK4 {np.mean([B[s][p]['calls']/B[s][p]['frames'] for s in seqs for p in B[s]]):.4f}")
fl = np.array([np.mean(j["flow_ms_mean"]) for j in tim["jobs"]])
print(f"D10 flow_ms_mean (tracker CPU, not detector) mean {fl.mean():.2f}")

# disjointness
dev = set(os.listdir("data/sportsmot/train"))
print("dev n", len(dev), "gate n", len(seqs), "intersection", len(dev & set(seqs)))
