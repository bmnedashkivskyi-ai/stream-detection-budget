import json, csv, hashlib, re, sys
import numpy as np
SENT = -1000000000.0
KF_SHA = "d3c3cbed95f4e8667f66ab2dd9fc30cd2c5fe4f5396b5b720c802aac05ba4f02"
CFG03 = "9797bca75e39ea3a61ab8c8f0a77fd9bd1dd19e4de0df22f7d3ab8fdb92b2b96"
CFG05 = "5f380186bdadfeb7af857e8496161a4f5fbc84540eb275e238eb8fb4c433f0d8"
M = "data_manifest/"

class Bad(Exception):
    pass

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

def need(c):
    if not c:
        raise Bad()

def lines(p):
    return [l for l in open(p).read().split("\n") if l.strip() != ""]

def sha_manifest(p):
    d = {}
    for l in lines(p):
        m = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", l)
        need(m)
        need(m.group(2) not in d)
        d[m.group(2)] = m.group(1)
    return d

def per_uid(man, fmt, uids):
    out = {}
    for u in uids:
        k = fmt % u
        need(k in man)
        out[u] = man[k]
    return out

def load_inputs(kind):
    uids = [l.strip() for l in lines(M + "d25_pp22_gate_videos.txt")]
    need(len(uids) == 40 and len(set(uids)) == 40)
    gt = sha_manifest(M + "d25_pp22_gate_gt.sha256")
    sub = "d25_kf" if kind == "kf" else "d25_kfv"
    gtk = per_uid(gt, "data/personpath22_%s/%%s/gt/gt.txt" % sub, uids)
    # exactly 40 per kind
    for pat in ("data/personpath22_d25/", "data/personpath22_d25_kf/", "data/personpath22_d25_kfv/"):
        n = len([k for k in gt if k.startswith(pat) and k.endswith("/gt/gt.txt")])
        need(n == 40)
    need(gt.get("data/personpath22_d25/keyframes.json") == KF_SHA)
    need(len(gt) == 40 * 3 + 2)
    rt = sha_manifest(M + "d25_pp22_gate_rtdetr.sha256")
    need(len(rt) == 40)
    rtk = per_uid(rt, "runs/dets_rtdetr/pp22_d25/%s.npz", uids)
    li = sha_manifest(M + "d25_pp22_gate_light.sha256")
    need(len(li) == 40)
    lik = per_uid(li, "runs/dets_light/pp22_d25/%s.npz", uids)
    return uids, gtk, rtk, lik

def load_file(path, tracker, kind, cfg, inp):
    uids, gtk, rtk, lik = inp
    meta = json.load(open(path + ".meta.json"))
    need(meta.get("det_score") == 0.6)
    need(meta.get("dets_sha256") == rtk)
    need(meta.get("eval_frames_sha256") == KF_SHA)
    need(meta.get("eval_gt_sha256") == gtk)
    need(meta.get("tracker") == tracker)
    if tracker == "light":
        need(meta.get("light_dets_sha256") == lik)
        need(meta.get("carrier_config_sha256") == cfg)
    gc = meta.get("git_commit")
    need(isinstance(gc, str) and gc != "")
    rows = list(csv.DictReader(open(path)))
    return meta, rows

def hota_table(rows, sched, nph, uids):
    t = {}
    for r in rows:
        if r["schedule"] != sched:
            continue
        t.setdefault(r["seq"], {})
        ph = int(r["phase"])
        need(ph not in t[r["seq"]])
        t[r["seq"]][ph] = float(r["HOTA"])
    need(sorted(t.keys()) == sorted(uids))
    out = {}
    for u in uids:
        need(sorted(t[u].keys()) == list(range(nph)))
        out[u] = float(np.mean([t[u][p] for p in range(nph)]))
    # note: rows of the schedule counted exactly
    need(sum(1 for r in rows if r["schedule"] == sched) == 40 * nph)
    return out

def boot(d):
    idx = np.random.default_rng(20261210).integers(0, 40, size=(10000, 40))
    m = d[idx].mean(axis=1)
    return float(np.percentile(m, 2.5))

def main():
    inp = load_inputs("kfv")
    uids = inp[0]
    m1, r1 = load_file("results/d25_gate_d10_vis.csv", "light", "kfv", CFG03, inp)
    m2, r2 = load_file("results/d25_gate_lk_vis.csv", "lk", "kfv", None, inp)
    need(m1["git_commit"] == m2["git_commit"])
    su = sorted(uids)
    C = hota_table(r1, "stride12", 12, su)
    B = hota_table(r2, "stride8", 8, su)
    d = np.array([C[u] - B[u] for u in su])
    return boot(d)

try:
    v = main()
except Exception:
    v = SENT
print(repr(v))
