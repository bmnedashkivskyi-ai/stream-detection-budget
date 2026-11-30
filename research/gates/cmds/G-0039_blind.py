import csv

COL = "MOTA"
BAD = -1000000000.0
SEQS = ["MOT17-02", "MOT17-04", "MOT17-05", "MOT17-09", "MOT17-10", "MOT17-11", "MOT17-13"]


def per_seq_mean(path):
    acc = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["schedule"] != "stride12":
                continue
            acc.setdefault(r["seq"], {}).setdefault(int(r["phase"]), []).append(float(r[COL]))
    if sorted(acc) != SEQS:
        return None
    out = {}
    for s in SEQS:
        if sorted(acc[s]) != list(range(12)) or any(len(v) != 1 for v in acc[s].values()):
            return None
        out[s] = sum(v[0] for v in acc[s].values()) / 12.0
    return out


def main():
    C = per_seq_mean("results/d17_mot17_sotg.csv")
    B = per_seq_mean("results/d17_mot17_d10.csv")
    if C is None or B is None:
        print(repr(BAD))
        return
    import numpy as np
    d = np.array([C[s] - B[s] for s in SEQS])
    print(repr(float(np.mean(d))))


main()
