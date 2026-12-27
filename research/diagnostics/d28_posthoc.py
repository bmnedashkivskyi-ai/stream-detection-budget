"""D28 post-hoc (after the results critique; hypothesis-generating, on used data): per set, the mean and
paired-bootstrap CI of F = D10 - LK s8, S = D10rt - D10, G = D10rt - LK s8 and E = LK every - LK s8 (HOTA);
between sets (failing - MOTSynth), unpaired bootstrap CI of the difference of means. 10,000 resamples,
numpy.random.default_rng(20261225), percentiles 2.5 / 97.5.
Usage (from the repo root): PYTHONPATH=research/diagnostics .venv/bin/python research/diagnostics/d28_posthoc.py > research/diagnostics/d28_posthoc_output.txt
"""
import numpy as np
from d28_reported import SETS, per_seq

SEED = 20261225


def ci(d):
    d = np.asarray(d)
    m = d[np.random.default_rng(SEED).integers(0, len(d), (10000, len(d)))].mean(1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def ci2(a, b):
    a, b = np.asarray(a), np.asarray(b)
    r = np.random.default_rng(SEED)
    m = a[r.integers(0, len(a), (10000, len(a)))].mean(1) - b[r.integers(0, len(b), (10000, len(b)))].mean(1)
    return a.mean() - b.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


V = {}
for name, (lk, d10, rt) in SETS.items():
    lk8, lke, a, b = per_seq(lk, "stride8"), per_seq(lk, "every"), per_seq(d10, "stride12"), per_seq(rt, "stride12")
    s = sorted(lk8)
    V[name] = {"F": [a[x] - lk8[x] for x in s], "S": [b[x] - a[x] for x in s],
               "G": [b[x] - lk8[x] for x in s], "E": [lke[x] - lk8[x] for x in s]}
    print(name)
    for k, v in V[name].items():
        m, lo, hi = ci(v)
        print(f"  {k}: mean {m:+.3f}  CI [{lo:+.3f}, {hi:+.3f}]")
print("failing - MOTSynth (unpaired)")
for f in ("PersonPath22", "Caltech"):
    for k in ("F", "S", "G", "E"):
        m, lo, hi = ci2(V[f][k], V["MOTSynth"][k])
        print(f"  {f} - MOTSynth {k}: {m:+.3f}  CI [{lo:+.3f}, {hi:+.3f}]")

from scipy.stats import spearmanr
import csv
from collections import defaultdict
q = defaultdict(lambda: defaultdict(dict))
for r in csv.DictReader(open("research/diagnostics/d28_detector_quality.csv")):
    q[r["set"]][r["detector"]][r["seq"]] = float(r["recall"])
print("Spearman(light recall, RT-DETR recall) per video")
for name in SETS:
    s = sorted(q[name]["light"])
    print(f"  {name}: {spearmanr([q[name]['light'][x] for x in s], [q[name]['rtdetr'][x] for x in s]).statistic:.3f}")
