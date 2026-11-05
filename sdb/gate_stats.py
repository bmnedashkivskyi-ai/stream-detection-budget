"""Gate statistics from the raw schedule CSV (sdb.run_schedules output).

Implements the metric texts of research/gates/G-0001..G-0003.toml.

Usage: python -m sdb.gate_stats MODE CSV [CSV ...]
MODE is G-0001, G-0002, G-0003 or proxy (dev). Rows of all CSVs are
concatenated. The value is printed last, via repr(). Gate modes need exactly
25 sequences, each with 1 every row, 16 stride16 rows (phases 0..15) and 1
trigger row; otherwise the value is -1000000000.0. proxy needs >= 1 sequence
with the same per-sequence completeness, and prints two lines.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

BAD = -1000000000.0
N_SEQ = 25
SEED = 20261105


def _load(paths):
    """Return {seq: {'every': [..], 'trigger': [..], 'stride': {phase: [..]}}} or None."""
    by_seq: dict = {}
    try:
        for p in paths:
            with open(p, newline="") as fh:
                rd = csv.DictReader(fh)
                if not {"schedule", "phase", "seq", "HOTA"} <= set(rd.fieldnames or []):
                    return None
                for r in rd:
                    h = float(r["HOTA"])
                    if not math.isfinite(h):
                        return None
                    d = by_seq.setdefault(r["seq"], {"every": [], "trigger": [], "stride": {}})
                    s, ph = r["schedule"], int(r["phase"])
                    if s == "every" and ph == -1:
                        d["every"].append(h)
                    elif s == "trigger" and ph == -1:
                        d["trigger"].append(h)
                    elif s == "stride16" and 0 <= ph <= 15:
                        d["stride"].setdefault(ph, []).append(h)
                    else:
                        return None
    except (OSError, ValueError, TypeError, csv.Error):
        return None
    return by_seq


def _per_seq(by_seq):
    """Sorted seq names and arrays E, S, T; None if any sequence is incomplete."""
    if not by_seq:
        return None
    seqs = sorted(by_seq)
    E, S, T = [], [], []
    for s in seqs:
        d = by_seq[s]
        if len(d["every"]) != 1 or len(d["trigger"]) != 1:
            return None
        if sorted(d["stride"]) != list(range(16)) or any(len(v) != 1 for v in d["stride"].values()):
            return None
        E.append(d["every"][0])
        T.append(d["trigger"][0])
        S.append(float(np.mean([d["stride"][p][0] for p in range(16)])))
    return seqs, np.array(E), np.array(S), np.array(T)


def compute(mode: str, paths) -> list[float]:
    """Values for MODE: one float for gates, two (every margin, rel gain) for proxy."""
    n_out = 2 if mode == "proxy" else 1
    data = _per_seq(_load(paths))
    if data is None or (mode != "proxy" and len(data[0]) != N_SEQ):
        return [BAD] * n_out
    seqs, E, S, T = data
    if mode == "G-0001":
        return [float((np.mean(T) - np.mean(S)) / np.mean(S))]
    if mode == "G-0002":
        return [float(np.mean(T) - np.mean(E))]
    if mode == "G-0003":
        d = T - S  # seqs sorted ascending by name
        idx = np.random.default_rng(SEED).integers(0, N_SEQ, size=(10000, N_SEQ))
        m = d[idx].mean(axis=1)
        return [float(np.percentile(m, 2.5))]
    if mode == "proxy":
        return [float(np.mean(T) - np.mean(E)),
                float((np.mean(T) - np.mean(S)) / np.mean(S))]
    raise ValueError(mode)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["G-0001", "G-0002", "G-0003", "proxy"])
    ap.add_argument("csv", nargs="+", type=Path, help="one or more CSVs, concatenated")
    a = ap.parse_args(argv)
    v = compute(a.mode, a.csv)
    if a.mode == "proxy":
        print(f"proxy_every_margin {v[0]!r}")
        print(f"proxy_rel_gain {v[1]!r}")
    else:
        print(repr(v[0]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
