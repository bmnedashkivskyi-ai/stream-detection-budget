import csv, json, hashlib, sys
import numpy as np
GID = "G-0063"
SENT = 1000000000.0
NEED_D10 = True
KF = "bfe0b1483b45ecde8bdd2e2b326c247fcb0e20f9499b17ecddee9b5eccbd72f3"

def man(path):
    out = {}
    for ln in open(path).read().splitlines():
        if not ln.strip():
            continue
        h, p = ln.split(None, 1)
        out[p.strip()] = h
    return out

def byseq(path, kind):
    d = {}
    for p, h in man(path).items():
        if p.endswith("keyframes.json"):
            continue
        parts = p.split("/")
        s = parts[2] if kind == "gt" else parts[-1][:-4]
        d[s] = h
    return d

def run():
    seqs = [l.strip() for l in open("data_manifest/d27_caltech_videos.txt") if l.strip()]
    assert len(seqs) == 40
    gtm = man("data_manifest/d27_caltech_gt.sha256")
    kfl = [p for p in gtm if p.endswith("keyframes.json")]
    if len(gtm) != 41 or len(kfl) != 1 or gtm[kfl[0]] != KF:
        return SENT
    gt = byseq("data_manifest/d27_caltech_gt.sha256", "gt")
    rt = byseq("data_manifest/d27_caltech_rtdetr.sha256", "npz")
    li = byseq("data_manifest/d27_caltech_light.sha256", "npz")
    if len(gt) != 40 or len(rt) != 40 or len(li) != 40 or set(gt) != set(seqs):
        return SENT
    files = [("results/d27_caltech_lk.csv", "lk")]
    if NEED_D10:
        files.append(("results/d27_caltech_d10.csv", "light"))
    metas = {}
    for f, trk in files:
        m = json.load(open(f + ".meta.json"))
        if m.get("det_score") != 0.6 or m.get("eval_frames_sha256") != KF: return SENT
        if m.get("eval_gt_sha256") != gt: return SENT
        if not m.get("git_commit"): return SENT
        if m.get("dets_sha256") != rt: return SENT
        if m.get("tracker") != trk: return SENT
        metas[trk] = m
    if NEED_D10:
        m = metas["light"]
        if m.get("carrier_config_sha256") != hashlib.sha256(open("configs/d10_attempt01.json", "rb").read()).hexdigest(): return SENT
        if m.get("light_dets_sha256") != li: return SENT
        if metas["light"]["git_commit"] != metas["lk"]["git_commit"]: return SENT

    def load(f, sched, nph):
        rows = {}
        for r in csv.DictReader(open(f)):
            if r["schedule"] == sched:
                rows.setdefault(r["seq"], []).append((int(r["phase"]), float(r["IDSW"])))
        if sorted(rows) != sorted(seqs): return None
        out = {}
        for s, v in rows.items():
            if sorted(p for p, _ in v) != list(range(nph)): return None
            out[s] = float(np.mean([x for _, x in v]))
        return out
    C = load("results/d27_caltech_d10.csv", "stride12", 12)
    B = load("results/d27_caltech_lk.csv", "stride8", 8)
    if C is None or B is None: return SENT
    d = np.array([C[s] - B[s] for s in sorted(seqs)])
    return float(d.mean())

def boot(d):
    idx = np.random.default_rng(20261223).integers(0, 40, size=(10000, 40))
    return float(np.percentile(d[idx].mean(axis=1), 2.5))

print(repr(float(run())))
