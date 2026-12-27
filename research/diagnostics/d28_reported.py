"""D28 (Goal 22): the decision rule of the Design Note (OC-205) and the reported quantities.

Per video: 12-phase-mean D10rt and D10 stride 12, 8-phase-mean LK stride 8, LK every frame (HOTA).
S = D10rt - D10, G = D10rt - LK s8; paired bootstrap over videos, 10,000 resamples,
numpy.random.default_rng(20261225), percentiles 2.5 / 97.5. Outcome per failing set (PersonPath22,
Caltech): sufficient (G lower > -1 and S lower > 0), partial (S lower > 0, G lower <= -1), not shown
(S lower <= 0). MOTSynth is the control. Also: Spearman correlation within each set between light
recall (research/diagnostics/d28_detector_quality.csv) and D10 - LK s8 HOTA; and a check that each
D10rt meta argv equals the original D10 argv except --light-dets, --carrier-config, --runs, --out,
--workers and --resume.

Usage: .venv/bin/python research/diagnostics/d28_reported.py > research/diagnostics/d28_reported_output.txt
"""
import csv
import json
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

SEED = 20261225
SETS = {"PersonPath22": ("results/d24_pp22_lk.csv", "results/d24_pp22_d10.csv", "results/d28_pp22_d10rt.csv"),
        "MOTSynth": ("results/d26_motsynth_lk.csv", "results/d26_motsynth_d10.csv", "results/d28_motsynth_d10rt.csv"),
        "Caltech": ("results/d27_caltech_lk.csv", "results/d27_caltech_d10.csv", "results/d28_caltech_d10rt.csv")}
REPLACED = {"--light-dets", "--carrier-config", "--runs", "--out", "--workers"}


def per_seq(path, schedule, col="HOTA"):
    acc = defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r["schedule"] == schedule:
            acc[r["seq"]].append(float(r[col]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def ci(d):
    d = np.asarray(d)
    idx = np.random.default_rng(SEED).integers(0, len(d), (10000, len(d)))
    m = d[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def strip(argv):
    out, i = [], 1
    while i < len(argv):
        if argv[i] == "--resume":
            i += 1
        elif argv[i] in REPLACED:
            out.append(argv[i]); i += 2
        else:
            out.append(argv[i]); i += 1
    return out


def main():
    q = defaultdict(dict)
    for r in csv.DictReader(open("research/diagnostics/d28_detector_quality.csv")):
        if r["detector"] == "light":
            q[r["set"]][r["seq"]] = float(r["recall"])
    for name, (lk, d10, rt) in SETS.items():
        o = json.load(open(d10 + ".meta.json"))["argv"]
        n = json.load(open(rt + ".meta.json"))["argv"]
        argv_ok = strip(o) == strip(n)
        lk8, lke, a, b = per_seq(lk, "stride8"), per_seq(lk, "every"), per_seq(d10, "stride12"), per_seq(rt, "stride12")
        seqs = sorted(lk8)
        assert sorted(a) == seqs == sorted(b) == sorted(lke), name
        S = [b[s] - a[s] for s in seqs]
        G = [b[s] - lk8[s] for s in seqs]
        E = [b[s] - lke[s] for s in seqs]
        sl, su = ci(S)
        gl, gu = ci(G)
        el, eu = ci(E)
        if name == "MOTSynth":
            outcome = "control (no outcome)"
        elif gl > -1 and sl > 0:
            outcome = "sufficient"
        elif sl > 0:
            outcome = "partial"
        else:
            outcome = "not shown"
        gap = [a[s] - lk8[s] for s in seqs]
        rho = spearmanr([q[name][s] for s in seqs], gap)
        print(f"{name} ({len(seqs)} videos; argv as the original D10 run except the replaced flags: {argv_ok})")
        print(f"  mean HOTA: LK every {np.mean([lke[s] for s in seqs]):.2f}, LK s8 {np.mean([lk8[s] for s in seqs]):.2f}, "
              f"D10 s12 {np.mean([a[s] for s in seqs]):.2f}, D10rt s12 {np.mean([b[s] for s in seqs]):.2f}")
        print(f"  S = D10rt - D10:     mean {np.mean(S):+.3f}  CI [{sl:.3f}, {su:.3f}]  negative on {sum(x < 0 for x in S)}")
        print(f"  G = D10rt - LK s8:   mean {np.mean(G):+.3f}  CI [{gl:.3f}, {gu:.3f}]  negative on {sum(x < 0 for x in G)}")
        print(f"  D10rt - LK every:    mean {np.mean(E):+.3f}  CI [{el:.3f}, {eu:.3f}]")
        print(f"  Spearman(light recall, D10 - LK s8 HOTA): rho {rho.statistic:+.3f}, p {rho.pvalue:.3f}")
        for col in ("DetA", "AssA", "MOTA", "IDF1", "IDSW"):
            x, y = per_seq(rt, "stride12", col), per_seq(d10, "stride12", col)
            d = [x[s] - y[s] for s in seqs]
            lo, hi = ci(d)
            print(f"  {col} D10rt - D10: mean {np.mean(d):+.3f}  CI [{lo:.3f}, {hi:.3f}]")
        print(f"  outcome: {outcome}")


if __name__ == "__main__":
    main()
