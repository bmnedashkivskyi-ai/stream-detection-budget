"""D10 per-attempt diagnostics (exploratory, dev GT). Usage: d10_attempt_diag.py NN

Means over the 45 train sequences of the per-sequence phase means for LK stride 8,
LK stride 12 (results/d10_dev_base.csv), D9 unchanged (results/d10_dev_d9ref.csv) and
attempt NN (results/d10_dev_attemptNN.csv); paired differences of the attempt against each
arm; veto share = sum snap_vetoed / sum snap_pairs from the attempt's timing file.
"""
import csv, collections, json, statistics as st, sys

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
        "D9 unchanged s12": per_seq("results/d10_dev_d9ref.csv", "stride12"),
        f"attempt {NN} s12": per_seq(f"results/d10_dev_attempt{NN}.csv", "stride12")}
seqs = sorted(arms["LK stride 8"])
assert all(sorted(a) == seqs for a in arms.values()) and len(seqs) == 45
print("| arm | " + " | ".join(M) + " |\n|---|" + "---|" * len(M))
for name, a in arms.items():
    print(f"| {name} | " + " | ".join(f"{st.mean(a[q][m] for q in seqs):.2f}" for m in M) + " |")
att = arms[f"attempt {NN} s12"]
print(f"\npaired mean difference, attempt {NN} minus arm (sequences better / 45 on HOTA):")
for name, a in list(arms.items())[:3]:
    diffs = {m: [att[q][m] - a[q][m] for q in seqs] for m in M}
    better = sum(x > 0 for x in diffs["HOTA"])
    print(f"- vs {name}: " + ", ".join(f"{m} {st.mean(diffs[m]):+.2f}" for m in M) + f"; HOTA better on {better}/45")
t = json.load(open(f"results/d10_dev_attempt{NN}.csv.timing.json"))
pairs = sum(j["snap_pairs"] for j in t["jobs"]); vet = sum(j["snap_vetoed"] for j in t["jobs"])
print(f"\nveto share: {vet}/{pairs} = {vet / pairs:.3f} of Hungarian pairs (all 540 jobs)")
