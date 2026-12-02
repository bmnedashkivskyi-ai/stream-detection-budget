import csv, numpy as np
SEQS = sorted("""dancetrack0052 dancetrack0053 dancetrack0055 dancetrack0057 dancetrack0061 dancetrack0062 dancetrack0066 dancetrack0068 dancetrack0069 dancetrack0072 dancetrack0074 dancetrack0075 dancetrack0080 dancetrack0082 dancetrack0083 dancetrack0086 dancetrack0087 dancetrack0096 dancetrack0098 dancetrack0099""".split())
SENT = -1000000000.0

def load(path, sched, n, col):
    rows = [r for r in csv.DictReader(open(path)) if r["schedule"] == sched]
    by = {}
    for r in rows:
        by.setdefault(r["seq"], []).append((r["phase"], float(r[col])))
    if sorted(by) != SEQS:
        return None
    out = {}
    for s, v in by.items():
        if len(v) != n or sorted(p for p, _ in v) != sorted(str(i) for i in range(n)):
            return None
        out[s] = float(np.mean([x for _, x in v]))
    return out

C = load("results/d20_train2_d10.csv", "stride12", 12, "HOTA")
B = load("results/d20_train2_lk8.csv", "stride8", 8, "HOTA")
if C is None or B is None:
    val = SENT
else:
    d = np.array([C[s] - B[s] for s in SEQS])
    idx = np.random.default_rng(20261202).integers(0, 20, size=(10000, 20))
    val = np.percentile(d[idx].mean(axis=1), 2.5)
print(repr(float(val)))
