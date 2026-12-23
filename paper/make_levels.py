"""Absolute metric levels and cached detector time of every arm that ran on held-out gate data.
Per arm: per-sequence mean over phases, then mean over sequences, of HOTA, DetA, AssA, MOTA, IDF1,
IDSW, expensive calls per frame, and detector ms per frame (calls x E + light_frames x L) / frames,
with E, L the per-sequence mean ms_per_frame of the expensive and light cache (frame 1 excluded);
light_frames from the timing file when present, else frames - calls for light-detector carriers,
0 otherwise. Reads committed results/*.csv and the local caches (sha256 in data_manifest/README.md).
Rows whose split names RT-DETR (Goals 17-21) use the RT-DETR expensive cache (EXPENSIVE below) and leave
the detector-ms column empty: RT-DETR's stored ms_per_frame includes CPU pre- and post-processing, so it
is not comparable with the torchvision caches, and no claim uses it. Goal 19's *_vis files are sdb.rescore outputs
(the same tracker runs scored against the visible key-frame boxes); their meta keeps the source run's argv.
Usage: .venv/bin/python paper/make_levels.py > paper/table_levels.csv"""
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

ARMS = [  # split, label, file, schedule, light detector used
    ("DanceTrack val", "every frame (LK)", "d7_val_gate", "every", False),
    ("DanceTrack val", "LK stride 4", "d19_val_lk4", "stride4", False),
    ("DanceTrack val", "LK stride 8", "d7_val_gate", "stride8", False),
    ("DanceTrack val", "LK stride 12", "d7_val_gate", "stride12", False),
    ("DanceTrack val", "D9 stride 12", "d9_val_gate", "stride12", True),
    ("DanceTrack val", "D10 stride 12", "d19_val_d10", "stride12", True),
    ("DanceTrack train2", "LK stride 8", "d20_train2_lk8", "stride8", False),
    ("DanceTrack train2", "D10 stride 12", "d20_train2_d10", "stride12", True),
    ("DanceTrack train2 (RT-DETR)", "every frame (LK)", "d23_train2_lk", "every", False),
    ("DanceTrack train2 (RT-DETR)", "LK stride 4", "d23_train2_lk", "stride4", False),
    ("DanceTrack train2 (RT-DETR)", "LK stride 8", "d23_train2_lk", "stride8", False),
    ("DanceTrack train2 (RT-DETR)", "LK stride 12", "d23_train2_lk", "stride12", False),
    ("DanceTrack train2 (RT-DETR)", "LK stride 16", "d23_train2_lk", "stride16", False),
    ("DanceTrack train2 (RT-DETR)", "D10 stride 12", "d23_train2_d10", "stride12", True),
    ("PersonPath22 (RT-DETR)", "every frame (LK)", "d24_pp22_lk", "every", False),
    ("PersonPath22 (RT-DETR)", "LK stride 4", "d24_pp22_lk", "stride4", False),
    ("PersonPath22 (RT-DETR)", "LK stride 8", "d24_pp22_lk", "stride8", False),
    ("PersonPath22 (RT-DETR)", "LK stride 12", "d24_pp22_lk", "stride12", False),
    ("PersonPath22 (RT-DETR)", "LK stride 16", "d24_pp22_lk", "stride16", False),
    ("PersonPath22 (RT-DETR)", "D10 stride 12", "d24_pp22_d10", "stride12", True),
    ("PersonPath22, Goal 19 (RT-DETR)", "LK stride 8", "d25_gate_lk", "stride8", False),
    ("PersonPath22, Goal 19 (RT-DETR)", "LK stride 12", "d25_gate_lk", "stride12", False),
    ("PersonPath22, Goal 19 (RT-DETR)", "D10 stride 12, light 0.3", "d25_gate_d10", "stride12", True),
    ("PersonPath22, Goal 19 (RT-DETR)", "D10 stride 12, light 0.5", "d25_gate_d10_05", "stride12", True),
    ("PersonPath22, Goal 19, visible (RT-DETR)", "LK stride 8", "d25_gate_lk_vis", "stride8", False),
    ("PersonPath22, Goal 19, visible (RT-DETR)", "LK stride 12", "d25_gate_lk_vis", "stride12", False),
    ("PersonPath22, Goal 19, visible (RT-DETR)", "D10 stride 12, light 0.3", "d25_gate_d10_vis", "stride12", True),
    ("PersonPath22, Goal 19, visible (RT-DETR)", "D10 stride 12, light 0.5", "d25_gate_d10_05_vis", "stride12", True),
    ("MOTSynth (RT-DETR)", "every frame (LK)", "d26_motsynth_lk", "every", False),
    ("MOTSynth (RT-DETR)", "LK stride 4", "d26_motsynth_lk", "stride4", False),
    ("MOTSynth (RT-DETR)", "LK stride 8", "d26_motsynth_lk", "stride8", False),
    ("MOTSynth (RT-DETR)", "LK stride 12", "d26_motsynth_lk", "stride12", False),
    ("MOTSynth (RT-DETR)", "LK stride 16", "d26_motsynth_lk", "stride16", False),
    ("MOTSynth (RT-DETR)", "D10 stride 12", "d26_motsynth_d10", "stride12", True),
    ("Caltech Pedestrians (RT-DETR)", "every frame (LK)", "d27_caltech_lk", "every", False),
    ("Caltech Pedestrians (RT-DETR)", "LK stride 4", "d27_caltech_lk", "stride4", False),
    ("Caltech Pedestrians (RT-DETR)", "LK stride 8", "d27_caltech_lk", "stride8", False),
    ("Caltech Pedestrians (RT-DETR)", "LK stride 12", "d27_caltech_lk", "stride12", False),
    ("Caltech Pedestrians (RT-DETR)", "LK stride 16", "d27_caltech_lk", "stride16", False),
    ("Caltech Pedestrians (RT-DETR)", "D10 stride 12", "d27_caltech_d10", "stride12", True),
    ("SportsMOT val", "LK stride 8", "d10_val_lk", "stride8", False),
    ("SportsMOT val", "LK stride 12", "d14_val_lk12", "stride12", False),
    ("SportsMOT val", "masked LK stride 12", "d14_val_lkb", "stride12", False),
    ("SportsMOT val", "D10 stride 12", "d10_val_gate", "stride12", True),
    ("SportsMOT val", "masked LK in D10 stride 12", "d15_val_lightb", "stride12", True),
    ("MOT17 train", "D10 stride 12", "d17_mot17_d10", "stride12", True),
    ("MOT17 train", "D17 (NanoTrack + LK) stride 12", "d17_mot17_sotg", "stride12", False),
]
CACHE = {"data/dancetrack/val": ("runs/dets/val", "runs/dets_light/val"),
         "data/dancetrack/train2": ("runs/dets/train2", "runs/dets_light/train2"),
         "data/sportsmot/val": ("runs/dets/sportsmot_val", "runs/dets_light/sportsmot_val"),
         "data/mot17/train": ("runs/dets/mot17_train", "runs/dets_light/mot17_train"),
         "data/personpath22": (None, "runs/dets_light/pp22"),
         "data/personpath22_d25": (None, "runs/dets_light/pp22_d25"),
         "data/motsynth": (None, "runs/dets_light/motsynth"),
         "data/caltech": (None, "runs/dets_light/caltech")}
EXPENSIVE = {"DanceTrack train2 (RT-DETR)": "runs/dets_rtdetr/train2",
             "PersonPath22 (RT-DETR)": "runs/dets_rtdetr/pp22",
             "PersonPath22, Goal 19 (RT-DETR)": "runs/dets_rtdetr/pp22_d25",
             "PersonPath22, Goal 19, visible (RT-DETR)": "runs/dets_rtdetr/pp22_d25",
             "MOTSynth (RT-DETR)": "runs/dets_rtdetr/motsynth",
             "Caltech Pedestrians (RT-DETR)": "runs/dets_rtdetr/caltech"}  # split -> expensive cache; ms left empty
KEYS = ("HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW")


def cache_ms(d, seq):
    return float(np.load(os.path.join(d, f"{seq}.npz"))["ms_per_frame"][1:].mean())


w = csv.writer(sys.stdout, lineterminator="\n")
w.writerow(["split", "arm", "file", "schedule", "n_seq", *KEYS, "calls_per_frame", "detector_ms_per_frame"])
for split, label, f, sched, light in ARMS:
    path = f"results/{f}.csv"
    meta = json.load(open(path + ".meta.json"))
    data = meta["argv"][meta["argv"].index("--data") + 1]
    ed, ld = CACHE[data]
    no_ms = split in EXPENSIVE
    if no_ms:
        ed = EXPENSIVE[split]
        assert meta["argv"][meta["argv"].index("--dets") + 1] == ed, (path, ed)
    lf = {}
    tp = path + ".timing.json"
    if os.path.exists(tp):
        for j in json.load(open(tp))["jobs"]:
            if "light_frames" in j:
                lf[(j["schedule"], str(j["phase"]), j["seq"])] = j["light_frames"]
    per = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(path)):
        if r["schedule"] != sched:
            continue
        q, calls, frames = r["seq"], int(r["calls"]), int(r["frames"])
        nl = lf.get((r["schedule"], r["phase"], q), frames - calls if light else 0)
        for k in KEYS:
            per[q][k].append(float(r[k]))
        per[q]["cpf"].append(calls / frames)
        if no_ms:
            continue
        t = calls * cache_ms(ed, q) + (nl * cache_ms(ld, q) if nl else 0.0)
        per[q]["ms"].append(t / frames)
    seqs = sorted(per)
    m = {k: np.mean([np.mean(per[q][k]) for q in seqs]) for k in (*KEYS, "cpf", *(() if no_ms else ("ms",)))}
    ms = "" if no_ms else f"{m['ms']:.2f}"
    w.writerow([split, label, f, sched, len(seqs), *(f"{m[k]:.2f}" for k in KEYS), f"{m['cpf']:.4f}", ms])
