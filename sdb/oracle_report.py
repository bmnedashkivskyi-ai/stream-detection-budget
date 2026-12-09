"""D22 report: stride (mean over phases and best phase) vs the call-timing oracle, per budget k.

table() pairs the two run_schedules CSVs per sequence; gains are oracle HOTA minus stride HOTA,
bootstrapped over sequences by paired_ci. stride_p0_err is the stride-k phase-0 total box error per
sequence, oracle_err the oracle's; both are summed over frames per sequence, then averaged over sequences.
table() also cross-checks the summary calls against the oracle CSV and the oracle against every stride phase. decision() is the D22 rule at 1-in-12.

CLI: python -m sdb.oracle_report STRIDE_CSV ORACLE_CSV SUMMARY_CSV --out results/d22_table.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

KS = (8, 12, 16)
FIELDS = ["k", "n_seq", "stride_hota", "best_phase_hota", "oracle_hota", "gain", "gain_lo", "gain_hi",
          "best_gain", "best_lo", "best_hi", "stride_calls", "oracle_calls", "stride_deta", "oracle_deta",
          "stride_assa", "oracle_assa", "stride_idsw", "oracle_idsw", "stride_p0_err", "oracle_err"]


def paired_ci(d: np.ndarray, seed: int = 20261207, n_boot: int = 10000) -> tuple[float, float, float]:
    """(mean, 2.5th, 97.5th percentile of the bootstrap means) of per-sequence differences d."""
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    m = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def _read(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def table(stride_csv: Path, oracle_csv: Path, summary_csv: Path) -> list[dict]:
    stride, oracle, summ = _read(stride_csv), _read(oracle_csv), _read(summary_csv)
    out = []
    for k in KS:
        by_seq: dict[str, list[dict]] = {}
        for r in stride:
            if r["schedule"] == f"stride{k}":
                by_seq.setdefault(r["seq"], []).append(r)
        orc = {}
        for r in oracle:
            if r["schedule"] == f"oracle{k}":
                if r["seq"] in orc:
                    raise ValueError(f"oracle{k}: duplicate sequence {r['seq']}")
                orc[r["seq"]] = r
        seqs = sorted(by_seq)
        if not seqs or seqs != sorted(orc):
            raise ValueError(f"k={k}: sequence sets differ (stride {seqs}, oracle {sorted(orc)})")
        for q in seqs:
            ph = sorted(int(r["phase"]) for r in by_seq[q])
            if ph != list(range(k)):
                raise ValueError(f"k={k} {q}: phases {ph}, need exactly 0..{k - 1}")
        err = {r["seq"]: r for r in summ if int(r["k"]) == k}
        if sorted(err) != seqs:
            raise ValueError(f"k={k}: summary sequence set differs from the run CSVs")
        for q in seqs:
            if float(err[q]["calls"]) != float(orc[q]["calls"]):
                raise ValueError(f"k={k} {q}: summary calls {err[q]['calls']} != oracle CSV calls "
                                 f"{orc[q]['calls']}")
            lowest = min(float(r["calls"]) for r in by_seq[q])
            if float(orc[q]["calls"]) > lowest:
                raise ValueError(f"k={k} {q}: oracle calls {orc[q]['calls']} exceed a stride phase "
                                 f"({lowest})")

        def smean(col):
            return np.array([np.mean([float(r[col]) for r in by_seq[q]]) for q in seqs])

        def o(col):
            return np.array([float(orc[q][col]) for q in seqs])
        s_hota, o_hota = smean("HOTA"), o("HOTA")
        best = np.array([max(float(r["HOTA"]) for r in by_seq[q]) for q in seqs])
        g, lo, hi = paired_ci(o_hota - s_hota)
        bg, blo, bhi = paired_ci(o_hota - best)
        out.append({
            "k": k, "n_seq": len(seqs), "stride_hota": float(s_hota.mean()),
            "best_phase_hota": float(best.mean()), "oracle_hota": float(o_hota.mean()),
            "gain": g, "gain_lo": lo, "gain_hi": hi, "best_gain": bg, "best_lo": blo, "best_hi": bhi,
            "stride_calls": float(smean("calls").mean()), "oracle_calls": float(o("calls").mean()),
            "stride_deta": float(smean("DetA").mean()), "oracle_deta": float(o("DetA").mean()),
            "stride_assa": float(smean("AssA").mean()), "oracle_assa": float(o("AssA").mean()),
            "stride_idsw": float(smean("IDSW").mean()), "oracle_idsw": float(o("IDSW").mean()),
            "stride_p0_err": float(np.mean([float(err[q]["stride_p0_err"]) for q in seqs])),
            "oracle_err": float(np.mean([float(err[q]["oracle_err"]) for q in seqs])),
        })
    return out


def decision(row12: dict) -> str:
    if row12["gain_lo"] >= 1.0:
        return "reopen"
    if row12["gain_hi"] < 1.0:
        return "close"
    return "inconclusive"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stride_csv", type=Path)
    ap.add_argument("oracle_csv", type=Path)
    ap.add_argument("summary_csv", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    rows = table(a.stride_csv, a.oracle_csv, a.summary_csv)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows({k: repr(v) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    for r in rows:
        print(r)
    r12 = next(r for r in rows if r["k"] == 12)
    print(f"decision@1in12: {decision(r12)} gain={r12['gain']} CI=[{r12['gain_lo']}, {r12['gain_hi']}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
