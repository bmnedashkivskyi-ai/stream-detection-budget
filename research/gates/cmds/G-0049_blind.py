import csv
import numpy as np

SEQS = ["dancetrack0052","dancetrack0053","dancetrack0055","dancetrack0057","dancetrack0061",
        "dancetrack0062","dancetrack0066","dancetrack0068","dancetrack0069","dancetrack0072",
        "dancetrack0074","dancetrack0075","dancetrack0080","dancetrack0082","dancetrack0083",
        "dancetrack0086","dancetrack0087","dancetrack0096","dancetrack0098","dancetrack0099"]

def main():
    rows = {}
    with open("results/d21_e2e_time.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["arm"] in ("d10_s12", "lk_s8") and r["seq"] in SEQS:
                rows.setdefault((r["seq"], r["arm"]), []).append((int(r["repeat"]), float(r["e2e_ms_per_frame"])))
    d = []
    for s in sorted(SEQS):
        c = rows.get((s, "d10_s12"), [])
        b = rows.get((s, "lk_s8"), [])
        if sorted(x[0] for x in c) != [1, 2, 3] or sorted(x[0] for x in b) != [1, 2, 3]:
            return 1000000000.0
        d.append(float(np.median([x[1] for x in c])) - float(np.median([x[1] for x in b])))
    d = np.array(d)
    idx = np.random.default_rng(20261203).integers(0, 20, size=(10000, 20))
    m = d[idx].mean(axis=1)
    return float(np.percentile(m, 97.5))

print(repr(main()))
