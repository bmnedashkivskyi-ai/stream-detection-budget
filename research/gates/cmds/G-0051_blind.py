import csv, json, hashlib, re, sys
import numpy as np
SEQS = "dancetrack0052 dancetrack0053 dancetrack0055 dancetrack0057 dancetrack0061 dancetrack0062 dancetrack0066 dancetrack0068 dancetrack0069 dancetrack0072 dancetrack0074 dancetrack0075 dancetrack0080 dancetrack0082 dancetrack0083 dancetrack0086 dancetrack0087 dancetrack0096 dancetrack0098 dancetrack0099".split()
SENT = 1000000000.0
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

d10 = read("results/d23_train2_d10.csv"); lk = read("results/d23_train2_lk.csv")
m1 = meta("results/d23_train2_d10.csv"); m2 = meta("results/d23_train2_lk.csv")
checks["d10 meta det_score/tracker light/dets_sha256"] = meta_ok(m1, "light")
checks["lk meta det_score/tracker lk/dets_sha256"] = meta_ok(m2, "lk")
checks["carrier_config_sha256 == sha256(configs/d10_attempt01.json)"] = m1.get("carrier_config_sha256") == sha("configs/d10_attempt01.json")
readme = {}
for line in open("data_manifest/README.md"):
    mm = re.match(r"^([0-9a-f]{64})\s+runs/dets_light/train2/(dancetrack\d+)\.npz\s*$", line)
    if mm: readme[mm.group(2)] = mm.group(1)
checks["README has 20 light train2 lines"] = sorted(readme) == SEQS
checks["light_dets_sha256 == README light lines"] = m1.get("light_dets_sha256") == readme
checks["same non-empty git_commit"] = bool(m1.get("git_commit")) and m1.get("git_commit") == m2.get("git_commit")
checks["d10: 20 seqs x 12 stride12 phases 0..11"] = counts_ok(d10, "stride12", 12)
checks["lk: 20 seqs x 8 stride8 phases 0..7"] = counts_ok(lk, "stride8", 8)
for k, v in checks.items(): print(k, v)
if not all(checks.values()):
    print(SENT)
else:
    d = np.array([mean(d10, "stride12", s, 'IDSW') - mean(lk, "stride8", s, 'IDSW') for s in SEQS])
    print(repr(float(d.mean())))
