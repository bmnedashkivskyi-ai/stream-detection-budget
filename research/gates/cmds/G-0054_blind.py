import csv, json, hashlib, os
import numpy as np
BAD = 1000000000.0
KF = "bb3a1a9a070582c90d03b86039783a4b745edf0dec02866aedaa6c76ba535d68"
VIDS = "uid_vid_00074 uid_vid_00097 uid_vid_00161 uid_vid_00195 uid_vid_00071 uid_vid_00223 uid_vid_00222 uid_vid_00215 uid_vid_00085 uid_vid_00006 uid_vid_00062 uid_vid_00050 uid_vid_00221 uid_vid_00059 uid_vid_00064 uid_vid_00040 uid_vid_00068 uid_vid_00047 uid_vid_00164 uid_vid_00011 uid_vid_00228 uid_vid_00201 uid_vid_00155 uid_vid_00167 uid_vid_00065 uid_vid_00159 uid_vid_00070 uid_vid_00226 uid_vid_00163 uid_vid_00038 uid_vid_00170 uid_vid_00028 uid_vid_00025 uid_vid_00055 uid_vid_00098 uid_vid_00079 uid_vid_00009 uid_vid_00014 uid_vid_00044 uid_vid_00002".split()

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

def manifest(p):
    d = {}
    for ln in open(p).read().splitlines():
        if not ln.strip():
            continue
        h, path = ln.split(None, 1)
        d[os.path.basename(path.strip())[:-4]] = h
    return d

def meta_ok(csvp, tracker, d10):
    m = json.load(open(csvp + ".meta.json"))
    ok = m.get("tracker") == tracker and m.get("det_score") == 0.6 and m.get("eval_frames_sha256") == KF
    rt = manifest("data_manifest/d24_pp22_rtdetr.sha256")
    ok = ok and len(rt) == 40 and m.get("dets_sha256") == rt
    if d10:
        ok = ok and m.get("carrier_config_sha256") == sha("configs/d10_attempt01.json")
        lt = manifest("data_manifest/d24_pp22_light.sha256")
        ok = ok and len(lt) == 40 and m.get("light_dets_sha256") == lt
    return ok, m

def rows(p):
    return list(csv.DictReader(open(p)))

def group(rs, sched, nph, col):
    # returns {seq: [values by phase]} or None if not exactly 40 seqs x nph phases (phases 0..nph-1, each once)
    g = {}
    for r in rs:
        if r["schedule"] == sched:
            g.setdefault(r["seq"], []).append((int(r["phase"]), float(r[col])))
    if sorted(g) != sorted(VIDS):
        return None
    out = {}
    for s, l in g.items():
        if sorted(p for p, _ in l) != list(range(nph)):
            return None
        out[s] = float(np.mean([v for _, v in l]))
    return out

def boot(d):
    idx = np.random.default_rng(20261209).integers(0, 40, size=(10000, 40))
    return float(np.percentile(d[idx].mean(axis=1), 2.5))

def main():
    if sorted(open("data_manifest/d24_pp22_videos.txt").read().split()) != sorted(VIDS): return BAD
    o1, m1 = meta_ok("results/d24_pp22_d10.csv", "light", True)
    o2, m2 = meta_ok("results/d24_pp22_lk.csv", "lk", False)
    if not (o1 and o2): return BAD
    if not m1.get("git_commit") or m1.get("git_commit") != m2.get("git_commit"): return BAD
    C = group(rows("results/d24_pp22_d10.csv"), "stride12", 12, "IDSW")
    B = group(rows("results/d24_pp22_lk.csv"), "stride8", 8, "IDSW")
    if C is None or B is None: return BAD
    d = np.array([C[s] - B[s] for s in sorted(VIDS)])
    return float(d.mean())

print(repr(float(main())))
