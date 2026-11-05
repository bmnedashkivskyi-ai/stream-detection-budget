"""D2 plan Task 4 Step 4: stop checks before attempt 1 (OC-013, OC-010).

Reads results/d2_dev_base.csv (Kalman, every + 16-phase stride 16) and prints
E = mean over sequences of per-sequence HOTA(every), S = mean over sequences
of the per-sequence 16-phase mean HOTA(stride16), and three checks:
  OC-013a: E >= 30.84 - 2.0     (LK dev every, results/d1_dev_base.csv)
  OC-013b: S >= 24.36 - 2.0     (LK dev stride16 16-phase mean)
  OC-010:  E >= 1.05 * S
Exit 0 if all hold, 1 otherwise. Values printed with repr().
"""
from __future__ import annotations

import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

LK_E, LK_S, MARGIN = 30.84, 24.36, 2.0


def main(path: str = "results/d2_dev_base.csv") -> int:
    every: dict[str, list[float]] = defaultdict(list)
    stride: dict[str, dict[int, float]] = defaultdict(dict)
    with open(Path(path), newline="") as fh:
        for r in csv.DictReader(fh):
            if r["schedule"] == "every":
                every[r["seq"]].append(float(r["HOTA"]))
            elif r["schedule"] == "stride16":
                stride[r["seq"]][int(r["phase"])] = float(r["HOTA"])
    seqs = sorted(every)
    assert seqs == sorted(stride) and len(seqs) == 5, seqs
    assert all(len(every[q]) == 1 and sorted(stride[q]) == list(range(16)) for q in seqs)
    E = st.mean(every[q][0] for q in seqs)
    S = st.mean(st.mean(stride[q].values()) for q in seqs)
    checks = {
        "OC-013a E >= 28.84": E >= LK_E - MARGIN,
        "OC-013b S >= 22.36": S >= LK_S - MARGIN,
        "OC-010 E >= 1.05*S": E >= 1.05 * S,
    }
    for q in seqs:
        print(f"{q} every={every[q][0]!r} stride16_mean={st.mean(stride[q].values())!r}")
    for k, v in checks.items():
        print(f"{k}: {'ok' if v else 'FAIL'}")
    print(f"E={E!r}")
    print(f"S={S!r}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
