"""D22 diagnostics (exploratory, dev only): numbers the outcome note cites beyond results/d22_table.csv.

Run from the repo root: .venv/bin/python research/diagnostics/d22_contrasts.py
Reads results/d22_stride_dev.csv, results/d22_oracle_dev.csv, results/d22_oracle_schedules.json and the
per-sequence tables runs/d22/oracle_A/<seq>.table.npy (sha256 in results/d22_oracle_tables.sha256).
Prints, per budget k: sequences where oracle > phase-mean stride; sequences where oracle IDSW < phase-mean
IDSW; mean per-sequence SD of HOTA over the k phases; and the mean own-detection error e(a, a) at oracle
call frames, at stride phase-0 call frames and over all frames (mean over sequences of per-sequence means).
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path("results")


def rows(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


stride = defaultdict(list)
for r in rows(R / "d22_stride_dev.csv"):
    stride[(int(r["schedule"][6:]), r["seq"])].append(r)
oracle = {(int(r["schedule"][6:]), r["seq"]): r for r in rows(R / "d22_oracle_dev.csv")}
sched = json.loads((R / "d22_oracle_schedules.json").read_text())
seqs = sorted({s for _, s in oracle})

for k in (8, 12, 16):
    up = idsw_down = 0
    sds = []
    e_orc, e_str, e_all = [], [], []
    for s in seqs:
        ph = stride[(k, s)]
        assert len(ph) == k
        h = np.array([float(r["HOTA"]) for r in ph])
        i = np.array([float(r["IDSW"]) for r in ph])
        o = oracle[(k, s)]
        up += float(o["HOTA"]) > h.mean()
        idsw_down += float(o["IDSW"]) < i.mean()
        sds.append(h.std(ddof=1))
        T = np.load(f"runs/d22/oracle_A/{s}.table.npy")
        diag = T[:, 0]
        n = len(diag)
        e_orc.append(diag[np.array(sched[str(k)][s]) - 1].mean())
        e_str.append(diag[np.arange(0, n, k)].mean())
        e_all.append(diag.mean())
    print(f"k={k} n_seq={len(seqs)} oracle>stride_mean={up} oracle_idsw<stride_mean_idsw={idsw_down} "
          f"phase_hota_sd_mean={np.mean(sds):.3f} e(a,a): oracle={np.mean(e_orc):.4f} "
          f"stride_p0={np.mean(e_str):.4f} all_frames={np.mean(e_all):.4f}")
