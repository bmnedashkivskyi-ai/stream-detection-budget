"""Goal 08 direction 2 grounding (exploratory dev, SportsMOT train, 45 sequences; existing LK
tracker output, no new carrier): where does LK stride 12 lose MOTA against LK stride 8?

Re-evaluates the stored LK base tracker files (runs/d10_dev/base_A/stride8_p0..7 and
stride12_p0..11, written by the run behind results/d10_dev_base.csv) with TrackEval CLEAR and
reports, per arm, the phase-mean then sequence-sum of GT boxes, TP, FN, FP, IDSW, Frag, and MOTA
= 1 - (FN + FP + IDSW) / GT, plus the stride12 - stride8 differences of each count, summed over
sequences (phase means per sequence first). Checks that the per-sequence MOTA and IDSW equal
results/d10_dev_base.csv.

Usage: PYTHONPATH=. python research/diagnostics/goal08_mota_decomp.py
"""
import collections
import csv
from pathlib import Path

import numpy as np

from sdb.evaluate import trackeval  # numpy alias shims applied on import

DATA = Path("data/sportsmot/train")
RUNS = Path("runs/d10_dev/base_A")
BASE = Path("results/d10_dev_base.csv")
KEYS = ["GT", "CLR_TP", "CLR_FN", "CLR_FP", "IDSW", "Frag"]


def clear_counts(tracker_dir, frames):
    ec = trackeval.Evaluator.get_default_eval_config()
    ec.update(USE_PARALLEL=False, PRINT_RESULTS=False, PRINT_CONFIG=False, TIME_PROGRESS=False,
              OUTPUT_SUMMARY=False, OUTPUT_DETAILED=False, PLOT_CURVES=False,
              DISPLAY_LESS_PROGRESS=True)
    dc = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dc.update(GT_FOLDER=str(DATA), TRACKERS_FOLDER=str(tracker_dir),
              OUTPUT_FOLDER=str(tracker_dir / "_eval_decomp"), SKIP_SPLIT_FOL=True,
              TRACKERS_TO_EVAL=[""], TRACKER_SUB_FOLDER="", SEQ_INFO=dict(frames),
              BENCHMARK="MOT17", SPLIT_TO_EVAL="train", PRINT_CONFIG=False)
    res, msg = trackeval.Evaluator(ec).evaluate([trackeval.datasets.MotChallenge2DBox(dc)],
                                                [trackeval.metrics.CLEAR()])
    assert msg["MotChallenge2DBox"][""] == "Success", msg
    out = {}
    for q, r in res["MotChallenge2DBox"][""].items():
        if q == "COMBINED_SEQ":
            continue
        c = r["pedestrian"]["CLEAR"]
        out[q] = {"GT": c["CLR_TP"] + c["CLR_FN"], "CLR_TP": c["CLR_TP"], "CLR_FN": c["CLR_FN"],
                  "CLR_FP": c["CLR_FP"], "IDSW": c["IDSW"], "Frag": c["Frag"],
                  "MOTA": 100 * c["MOTA"]}
    return out


def main():
    base = collections.defaultdict(dict)
    frames = {}
    for r in csv.DictReader(open(BASE)):
        base[(r["schedule"], int(r["phase"]))][r["seq"]] = r
        frames[r["seq"]] = int(r["frames"])
    seqs = sorted(frames)
    assert len(seqs) == 45
    arms = {}
    for sch, n in (("stride8", 8), ("stride12", 12)):
        per = collections.defaultdict(lambda: collections.defaultdict(list))
        for p in range(n):
            got = clear_counts(RUNS / f"{sch}_p{p}", frames)
            for q in seqs:
                b = base[(sch, p)][q]
                assert abs(got[q]["MOTA"] - float(b["MOTA"])) < 1e-6 and got[q]["IDSW"] == int(b["IDSW"]), (sch, p, q)
                for k in KEYS:
                    per[q][k].append(got[q][k])
            print(f"evaluated {sch} p{p}", flush=True)
        arms[sch] = {q: {k: float(np.mean(v)) for k, v in d.items()} for q, d in per.items()}
    print("SportsMOT train, 45 sequences; per sequence the mean over phases, then the sum over sequences")
    print("| arm | " + " | ".join(KEYS) + " | MOTA (pooled) |")
    print("|---|" + "---|" * (len(KEYS) + 1))
    for sch, d in arms.items():
        s = {k: sum(d[q][k] for q in seqs) for k in KEYS}
        mota = 100 * (1 - (s["CLR_FN"] + s["CLR_FP"] + s["IDSW"]) / s["GT"])
        print(f"| LK {sch} | " + " | ".join(f"{s[k]:.1f}" for k in KEYS) + f" | {mota:.2f} |")
    gt = sum(arms["stride8"][q]["GT"] for q in seqs)
    print("stride12 - stride8, summed over sequences (share of GT boxes in MOTA points):")
    for k in ("CLR_FN", "CLR_FP", "IDSW", "Frag"):
        dd = sum(arms["stride12"][q][k] - arms["stride8"][q][k] for q in seqs)
        print(f"  {k}: {dd:+.1f} ({-100 * dd / gt:+.3f} MOTA points)" if k != "Frag" else f"  {k}: {dd:+.1f}")
    for k in ("CLR_FN", "CLR_FP", "IDSW"):
        dm = np.array([-100 * (arms["stride12"][q][k] - arms["stride8"][q][k]) / arms["stride8"][q]["GT"]
                       for q in seqs])
        print(f"  per-sequence MOTA contribution of {k}: mean {dm.mean():+.3f}, lower on {(dm < 0).sum()}/45")


if __name__ == "__main__":
    main()
