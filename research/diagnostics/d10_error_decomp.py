"""D10 error decomposition on dev (SportsMOT train, 45 sequences; exploratory, dev GT only).

Re-scores the existing dev tracker files (A passes, byte-identical to B) with TrackEval and keeps
the parts that MOTA and DetA are made of, to choose Goal 07 direction 2 (owner: "a direction that
does not make MOTA and DetA worse"):
  CLEAR: CLR_TP, CLR_FN, CLR_FP, IDSW, MOTA  (MOTA = 1 - (FN + FP + IDSW) / GT)
  HOTA:  DetA, DetRe, DetPr, LocA, AssA, HOTA (means over the 19 alpha thresholds)
Arms: LK stride 8 (runs/d10_dev/base_A, 8 phases), LK stride 12 (base_A, 12 phases), D9 unchanged
(runs/d10_dev/d9ref_A, 12 phases), D10 attempt 01 (runs/d10_dev/attempt01_A, 12 phases).
Writes research/diagnostics/d10_error_decomp.csv (one row per arm, phase, sequence) and prints the
per-arm means of the per-sequence phase means and the paired differences against LK stride 8.
Run: .venv/bin/python research/diagnostics/d10_error_decomp.py   (4 processes, about 15 min)
"""
from __future__ import annotations

import configparser
import csv
import statistics as st
import sys
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/sportsmot/train"
OUT = ROOT / "research/diagnostics/d10_error_decomp.csv"
ARMS = [("LK s8", "base_A", "stride8", 8), ("LK s12", "base_A", "stride12", 12),
        ("D9 s12", "d9ref_A", "stride12", 12), ("D10 s12", "attempt01_A", "stride12", 12)]
FIELDS = ["HOTA", "DetA", "DetRe", "DetPr", "LocA", "AssA", "MOTA", "CLR_TP", "CLR_FN", "CLR_FP",
          "IDSW", "GT"]


def seqs():
    out = {}
    for q in sorted(p.name for p in DATA.iterdir()):
        c = configparser.ConfigParser()
        c.read(DATA / q / "seqinfo.ini")
        out[q] = int(c["Sequence"]["seqLength"])
    return out


def score(task):
    arm, d, sch, ph = task
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    sys.path.insert(0, str(ROOT))
    import sdb.evaluate  # noqa: F401  (restores numpy aliases TrackEval needs)
    import numpy as np
    import trackeval
    folder = ROOT / "runs/d10_dev" / d / f"{sch}_p{ph}"
    ev = trackeval.Evaluator.get_default_eval_config()
    ev.update(USE_PARALLEL=False, PRINT_RESULTS=False, PRINT_CONFIG=False, TIME_PROGRESS=False,
              OUTPUT_SUMMARY=False, OUTPUT_DETAILED=False, PLOT_CURVES=False,
              DISPLAY_LESS_PROGRESS=True)
    ds = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds.update(GT_FOLDER=str(DATA), TRACKERS_FOLDER=str(folder), OUTPUT_FOLDER=str(folder / "_eval"),
              SKIP_SPLIT_FOL=True, TRACKERS_TO_EVAL=[""], TRACKER_SUB_FOLDER="",
              SEQ_INFO=seqs(), BENCHMARK="MOT17", SPLIT_TO_EVAL="train", PRINT_CONFIG=False)
    res, msg = trackeval.Evaluator(ev).evaluate(
        [trackeval.datasets.MotChallenge2DBox(ds)],
        [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR()])
    assert msg["MotChallenge2DBox"][""] == "Success", msg
    rows = []
    for q, r in res["MotChallenge2DBox"][""].items():
        if q == "COMBINED_SEQ":
            continue
        h, c = r["pedestrian"]["HOTA"], r["pedestrian"]["CLEAR"]
        rows.append({"arm": arm, "phase": ph, "seq": q,
                     **{k: 100 * float(np.mean(h[k])) for k in
                        ("HOTA", "DetA", "DetRe", "DetPr", "LocA", "AssA")},
                     "MOTA": 100 * float(c["MOTA"]),
                     **{k: int(c[k]) for k in ("CLR_TP", "CLR_FN", "CLR_FP", "IDSW")},
                     "GT": int(c["CLR_TP"] + c["CLR_FN"])})
    return rows


def main():
    tasks = [(a, d, s, p) for a, d, s, n in ARMS for p in range(n)]
    with get_context("spawn").Pool(4) as pool:
        rows = [r for rs in pool.map(score, tasks, chunksize=1) for r in rs]
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["arm", "phase", "seq", *FIELDS])
        w.writeheader()
        w.writerows(rows)
    per = {}  # arm -> seq -> field -> phase mean
    for a, *_ in ARMS:
        by = {}
        for r in rows:
            if r["arm"] == a:
                by.setdefault(r["seq"], []).append(r)
        per[a] = {q: {k: st.mean(float(x[k]) for x in rs) for k in FIELDS} for q, rs in by.items()}
    qs = sorted(per["LK s8"])
    assert all(sorted(per[a]) == qs for a in per) and len(qs) == 45
    print("means over 45 dev sequences of per-sequence phase means (exploratory, dev)")
    print("| arm | " + " | ".join(FIELDS) + " |")
    for a in per:
        print(f"| {a} | " + " | ".join(f"{st.mean(per[a][q][k] for q in qs):.2f}" for k in FIELDS) + " |")
    print("\npaired mean differences against LK s8 (and sequences where the arm is lower)")
    for a in list(per)[1:]:
        parts = []
        for k in FIELDS:
            d = [per[a][q][k] - per["LK s8"][q][k] for q in qs]
            parts.append(f"{k} {st.mean(d):+.2f} ({sum(x < 0 for x in d)}/45 lower)")
        print(f"- {a}: " + "; ".join(parts))
    print("\nshares of the MOTA gap against LK s8, per arm: (dFN, dFP, dIDSW) / GT, summed over sequences")
    for a in list(per)[1:]:
        gt = sum(per["LK s8"][q]["GT"] for q in qs)
        print(f"- {a}: " + ", ".join(
            f"{k} {100 * sum(per[a][q][k] - per['LK s8'][q][k] for q in qs) / gt:+.2f} pts of MOTA-equivalent"
            for k in ("CLR_FN", "CLR_FP", "IDSW")))
    print("\noutput boxes per sequence (CLR_TP + CLR_FP), mean over sequences of phase means")
    for a in per:
        print(f"- {a}: {st.mean(per[a][q]['CLR_TP'] + per[a][q]['CLR_FP'] for q in qs):.2f}")


if __name__ == "__main__":
    main()
