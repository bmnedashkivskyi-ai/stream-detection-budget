"""D27 reported (not gated) numbers for the outcome note, from tracked raw files.

Run from the repo root: .venv/bin/python research/diagnostics/d27_reported.py
Reads results/d27_caltech_{lk,d10}.csv (+ results/d27_caltech_d10.csv.timing.json).
Per video each arm is the mean over its phases; then the mean over the videos. Paired bootstrap CIs:
10,000 resamples over videos, numpy default_rng(20261223) (the gates' seed), percentiles 2.5 / 97.5.
"""
import csv
import json
from collections import defaultdict

import numpy as np

COLS = ("HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW", "calls")


def per_seq(path, schedule):
    acc = defaultdict(list)
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r["schedule"] == schedule:
                acc[r["seq"]].append({c: float(r[c]) for c in COLS})
    return {s: {c: np.mean([x[c] for x in v]) for c in COLS} for s, v in sorted(acc.items())}


def ci(d, seed=20261223):
    idx = np.random.default_rng(seed).integers(0, len(d), (10000, len(d)))
    m = d[idx].mean(axis=1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def diff(a, b, col):
    seqs = sorted(a)
    assert seqs == sorted(b)
    return np.array([a[s][col] - b[s][col] for s in seqs])


def line(label, a, b, col):
    d = diff(a, b, col)
    m, lo, hi = ci(d)
    print(f"{label} {col}: mean {m:.3f} median {np.median(d):.3f} CI [{lo:.3f}, {hi:.3f}]; "
          f"negative on {int((d < 0).sum())} of {len(d)}")


LK = "results/d27_caltech_lk.csv"
arms = {s: per_seq(LK, s) for s in ("every", "stride4", "stride8", "stride12", "stride16")}
d10 = per_seq("results/d27_caltech_d10.csv", "stride12")
assert all(len(x) == 40 for x in (*arms.values(), d10))
print("== 40 Caltech Pedestrians videos, frames 1..900, every frame scored; means "
      "(HOTA, DetA, AssA, MOTA, IDF1, IDSW per video, RT-DETR calls per video-phase):")
for name, arm in (*((f"LK {k}", v) for k, v in arms.items()), ("D10 stride12", d10)):
    print(f"  {name}: " + ", ".join(f"{c}={np.mean([arm[s][c] for s in arm]):.2f}" for c in COLS))
lk8, lk12, every = arms["stride8"], arms["stride12"], arms["every"]
for col in ("HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW"):
    line("D10 s12 - LK s8", d10, lk8, col)
for col in ("HOTA", "DetA", "AssA", "IDSW"):
    line("D10 s12 - LK s12 (equal calls)", d10, lk12, col)
line("LK s8 - LK s12", lk8, lk12, "HOTA")
h = np.array([every[s]["HOTA"] for s in sorted(every)])
print(f"LK every per-video HOTA: min {h.min():.1f} median {np.median(h):.1f} max {h.max():.1f}")
dh = diff(d10, lk8, "HOTA")
for name, ref in (("LK every", every), ("LK s8", lk8)):
    r = np.array([ref[s]["HOTA"] for s in sorted(ref)])
    o = np.argsort(r, kind="stable")
    print(f"D10 s12 - LK s8 HOTA against {name} HOTA per video: r {np.corrcoef(dh, r)[0, 1]:.2f}; "
          f"mean on the 20 lower {dh[o[:20]].mean():.2f}, on the 20 higher {dh[o[20:]].mean():.2f}")

jobs = json.load(open("results/d27_caltech_d10.csv.timing.json"))["jobs"]
lf = sum(j["light_frames"] for j in jobs)
fr = sum(j["frames"] for j in jobs)
print(f"D10 light-detector frames {lf} of {fr} video-phase frames ({100 * lf / fr:.1f}%)")

# D27 additions: subgroups by frame shift and by the post-hoc alignment diagnostic, recording sets, zero-HOTA videos.
shift = dict(ln.split() for ln in open("data_manifest/d27_caltech_shifts.txt").read().splitlines())
best = {}
for ln in open("research/diagnostics/d27_align40.txt").read().splitlines():
    if ln.startswith("c"):
        best[ln.split()[0]] = int(ln.split("best=")[1])
seqs = sorted(d10)
dg = {"HOTA s12-s8": diff(d10, lk8, "HOTA"), "IDSW s12-s8": diff(d10, lk8, "IDSW"), "LK s8-s12": diff(lk8, lk12, "HOTA")}
for gname, keep in (("shifted", [shift[s] == "1" for s in seqs]), ("unshifted", [shift[s] == "0" for s in seqs]),
                    ("align best 0", [best[s] == 0 for s in seqs]), ("align best != 0", [best[s] != 0 for s in seqs])):
    k = np.array(keep)
    print(f"subgroup {gname} (n {k.sum()}): " + ", ".join(f"{n} mean {v[k].mean():.3f}" for n, v in dg.items()))
sets = sorted({s[:3] for s in seqs})
print(f"recording sets {len(sets)}: " + ", ".join(f"{t} {sum(s[:3] == t for s in seqs)}" for t in sets))
print("videos with LK every-frame HOTA 0: " + ", ".join(s for s in seqs if every[s]["HOTA"] == 0))
print(f"alignment best offset 0 on {sum(best[s] == 0 for s in seqs)} of 40")
