import csv, json, hashlib, sys
import numpy as np
SEQS = "ms394, ms014, ms591, ms274, ms285, ms034, ms294, ms457, ms677, ms478, ms707, ms154, ms261, ms397, ms496, ms423, ms204, ms548, ms017, ms130, ms292, ms305, ms179, ms307, ms414, ms268, ms474, ms602, ms325, ms213, ms142, ms542, ms613, ms148, ms040, ms408, ms616, ms581, ms742, ms379".split(", ")
KF = "47ac8ec445e9fdedd2488d8397453d7b19f824bdcf9e2da5b9c2e328339686bf"
def man(p):
    out = []
    for ln in open(p).read().splitlines():
        if ln.strip():
            h, path = ln.split(None, 1)
            out.append((h, path.strip()))
    return out
def seqmap(p, suffix):
    m = {}
    for h, path in man(p):
        if path.endswith(suffix):
            m[path.split("/")[-2] if suffix == "/gt/gt.txt" else path.split("/")[-1][:-4]] = h
    return m
def load(p):
    rows = list(csv.DictReader(open(p)))
    meta = json.load(open(p + ".meta.json"))
    return rows, meta
def common_ok(meta, tracker, gtm, rtm):
    return (meta.get("det_score") == 0.6 and meta.get("eval_frames_sha256") == KF
            and meta.get("eval_gt_sha256") == gtm and bool(meta.get("git_commit"))
            and meta.get("dets_sha256") == rtm and meta.get("tracker") == tracker)
def per_seq(rows, sched, nph, col):
    d = {}
    for r in rows:
        if r["schedule"] == sched:
            d.setdefault(r["seq"], []).append((int(r["phase"]), float(r[col])))
    if set(d) != set(SEQS): return None
    out = {}
    for s, v in d.items():
        if sorted(p for p, _ in v) != list(range(nph)): return None
        out[s] = float(np.mean([x for _, x in v]))
    return out
gtl = man("data_manifest/d26_motsynth_gt.sha256")
gtm = {p.split("/")[-3]: h for h, p in gtl if p.endswith("/gt/gt.txt")}
kfl = [h for h, p in gtl if p.endswith("keyframes.json")]
gt_ok = len(gtl) == 41 and len(gtm) == 40 and set(gtm) == set(SEQS) and kfl == [KF]
rtm = seqmap("data_manifest/d26_motsynth_rtdetr.sha256", ".npz")
rt_ok = len(rtm) == 40 and set(rtm) == set(SEQS) and len(man("data_manifest/d26_motsynth_rtdetr.sha256")) == 40
vids = [l.strip() for l in open("data_manifest/d26_motsynth_videos.txt") if l.strip()]
vid_ok = sorted(vids) == sorted(SEQS) and len(vids) == 40

BAD = -1000000000.0
def main():
    if not (gt_ok and rt_ok and vid_ok): return BAD
    r1, m1 = load("results/d26_motsynth_d10.csv")
    r2, m2 = load("results/d26_motsynth_lk.csv")
    if not (common_ok(m1, "light", gtm, rtm) and common_ok(m2, "lk", gtm, rtm)): return BAD
    lm = seqmap("data_manifest/d26_motsynth_light.sha256", ".npz")
    if len(lm) != 40 or set(lm) != set(SEQS): return BAD
    if m1.get("carrier_config_sha256") != hashlib.sha256(open("configs/d10_attempt01.json","rb").read()).hexdigest(): return BAD
    if m1.get("light_dets_sha256") != lm: return BAD
    if m1["git_commit"] != m2["git_commit"]: return BAD
    C = per_seq(r1, "stride12", 12, "HOTA"); B = per_seq(r2, "stride8", 8, "HOTA")
    if C is None or B is None: return BAD
    names = sorted(SEQS)
    d = np.array([C[s] - B[s] for s in names])
    idx = np.random.default_rng(20261218).integers(0, 40, size=(10000, 40))
    return float(np.percentile(d[idx].mean(axis=1), 2.5))
print(repr(main()))
