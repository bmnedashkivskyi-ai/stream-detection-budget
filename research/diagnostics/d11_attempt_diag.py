"""D11 per-attempt diagnostics (exploratory, dev GT). Usage: d11_attempt_diag.py NN

Means over the 45 train sequences of the per-sequence phase means for LK stride 8,
LK stride 12 (results/d10_dev_base.csv), D10 attempt 01 (results/d10_dev_attempt01.csv) and
D11 attempt NN (results/d11_dev_attemptNN.csv); paired differences of the attempt against each
arm; from the attempt's timing file: veto share = snap_vetoed / snap_pairs, consistency-rejected
share = consist_rejected / (snap_pairs - snap_vetoed) (D10 snaps undone), and re-acquired snaps
per non-vetoed Hungarian pair (reacq_snapped / (snap_pairs - snap_vetoed)).
"""
import csv, collections, json, os, statistics as st, sys
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[2])  # paths below are repository-relative

NN = sys.argv[1]
M = ["HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW"]


def per_seq(path, schedule):
    d = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r["schedule"] == schedule:
            d[r["seq"]].append(r)
    return {q: {m: st.mean(float(x[m]) for x in rows) for m in M} for q, rows in d.items()}


arms = {"LK stride 8": per_seq("results/d10_dev_base.csv", "stride8"),
        "LK stride 12": per_seq("results/d10_dev_base.csv", "stride12"),
        "D10 attempt 01 s12": per_seq("results/d10_dev_attempt01.csv", "stride12"),
        f"D11 attempt {NN} s12": per_seq(f"results/d11_dev_attempt{NN}.csv", "stride12")}
seqs = sorted(arms["LK stride 8"])
assert all(sorted(a) == seqs for a in arms.values()) and len(seqs) == 45
print("| arm | " + " | ".join(M) + " |\n|---|" + "---|" * len(M))
for name, a in arms.items():
    print(f"| {name} | " + " | ".join(f"{st.mean(a[q][m] for q in seqs):.2f}" for m in M) + " |")
att = arms[f"D11 attempt {NN} s12"]
print(f"\npaired mean difference, D11 attempt {NN} minus arm (sequences better / 45 on HOTA and MOTA):")
for name, a in list(arms.items())[:3]:
    diffs = {m: [att[q][m] - a[q][m] for q in seqs] for m in M}
    hb = sum(x > 0 for x in diffs["HOTA"]); mb = sum(x > 0 for x in diffs["MOTA"])
    print(f"- vs {name}: " + ", ".join(f"{m} {st.mean(diffs[m]):+.2f}" for m in M)
          + f"; HOTA better on {hb}/45, MOTA better on {mb}/45")
t = json.load(open(f"results/d11_dev_attempt{NN}.csv.timing.json"))
assert len(t["jobs"]) == 540
s = {k: sum(j[k] for j in t["jobs"]) for k in ("snap_pairs", "snap_vetoed", "consist_rejected", "reacq_snapped")}
kept = s["snap_pairs"] - s["snap_vetoed"]
print(f"\nsums over 540 jobs: {s}")
print(f"veto share: {s['snap_vetoed'] / s['snap_pairs']:.3f} of Hungarian pairs")
print(f"consistency-rejected share: {s['consist_rejected'] / kept:.3f} of non-vetoed pairs")
print(f"re-acquired snaps: {s['reacq_snapped'] / kept:.4f} per non-vetoed pair")
