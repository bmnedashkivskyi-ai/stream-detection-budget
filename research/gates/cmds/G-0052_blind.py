import csv, json, hashlib, re, sys
import numpy as np
SEQS = "dancetrack0052 dancetrack0053 dancetrack0055 dancetrack0057 dancetrack0061 dancetrack0062 dancetrack0066 dancetrack0068 dancetrack0069 dancetrack0072 dancetrack0074 dancetrack0075 dancetrack0080 dancetrack0082 dancetrack0083 dancetrack0086 dancetrack0087 dancetrack0096 dancetrack0098 dancetrack0099".split()
SENT = -1000000000.0
checks = {}
def read(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))
def meta(p):
    with open(p + ".meta.json") as f:
        return json.load(f)
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
def manifest(p):
    d = {}
    for line in open(p):
        line = line.strip()
        if line:
            h, path = line.split(None, 1)
            d[re.search(r"(dancetrack\d+)\.npz$", path).group(1)] = h
    return d
def counts_ok(rows, sched, n):
    ok = sorted(set(r["seq"] for r in rows if r["schedule"] == sched)) == SEQS
    for s in SEQS:
        ph = sorted(int(r["phase"]) for r in rows if r["schedule"] == sched and r["seq"] == s)
        ok = ok and ph == list(range(n))
    return ok
def mean(rows, sched, s, col):
    v = [float(r[col]) for r in rows if r["schedule"] == sched and r["seq"] == s]
    return sum(v) / len(v)
def boot(d):
    idx = np.random.default_rng(20261208).integers(0, 20, size=(10000, 20))
    return float(np.percentile(d[idx].mean(axis=1), 2.5))
man = manifest("data_manifest/d23_train2_rtdetr.sha256")
checks["manifest has 20 expected seqs"] = sorted(man) == SEQS
def meta_ok(m, tracker):
    return m.get("det_score") == 0.6 and m.get("tracker") == tracker and m.get("dets_sha256") == man

lk = read("results/d23_train2_lk.csv"); m2 = meta("results/d23_train2_lk.csv")
checks["lk meta det_score/tracker lk/dets_sha256"] = meta_ok(m2, "lk")
checks["lk: 20 seqs x 8 stride8 (0..7) and 12 stride12 (0..11)"] = counts_ok(lk, "stride8", 8) and counts_ok(lk, "stride12", 12)
for k, v in checks.items(): print(k, v)
if not all(checks.values()):
    print(SENT)
else:
    d = np.array([mean(lk, "stride8", s, "HOTA") - mean(lk, "stride12", s, "HOTA") for s in SEQS])
    print(repr(boot(d)))
