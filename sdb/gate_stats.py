"""Gate statistics from the raw schedule CSV (sdb.run_schedules output).

Implements the metric texts of research/gates/G-0001..G-0003.toml.

Usage: python -m sdb.gate_stats MODE CSV [CSV ...]
       python -m sdb.gate_stats validity CSV [CSV ...] --sha HEX [--expect-seqs NAME ...]
MODE is G-0001, G-0002, G-0003 (exactly one CSV) or proxy (dev; several CSVs,
concatenated). validity checks the concatenated rows (frames constant per
sequence, trigger calls <= 1 + (frames-1)//16, config sha, expected sequence
set, no duplicate rows) and prints "validity ok" (exit 0) or the violations
(exit 1). The value is printed last, via repr(). Gate modes need exactly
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


def validity_violations(paths, sha, expect_seqs=None) -> list[str]:
    """List of violation messages over the concatenated rows; [] if valid."""
    out: list[str] = []
    rows = []
    try:
        for p in paths:
            with open(p, newline="") as fh:
                rd = csv.DictReader(fh)
                need = {"schedule", "phase", "seq", "calls", "frames", "config_sha256"}
                if not need <= set(rd.fieldnames or []):
                    return [f"{p}: missing columns {sorted(need - set(rd.fieldnames or []))}"]
                rows += [dict(r, _n=str(p)) for r in rd]
    except (OSError, csv.Error) as e:
        return [f"unreadable: {e}"]
    frames: dict = {}
    seen: dict = {}
    trig_shas = set()
    for r in rows:
        seq, sch = r["seq"], r["schedule"]
        try:
            fr, calls, ph = int(r["frames"]), int(r["calls"]), int(r["phase"])
        except ValueError:
            out.append(f"non-integer frames/calls/phase in row {sch} {r['phase']} {seq}")
            continue
        frames.setdefault(seq, set()).add(fr)
        key = (sch, ph, seq)
        seen[key] = seen.get(key, 0) + 1
        if sch == "trigger":
            cap = 1 + (fr - 1) // 16
            if calls > cap:
                out.append(f"cap: trigger {seq} calls {calls} > {cap} (frames {fr})")
            trig_shas.add(r["config_sha256"])
        elif r["config_sha256"] != "":
            out.append(f"sha: {sch} row {ph} {seq} has non-empty config_sha256")
    for seq in sorted(frames):
        if len(frames[seq]) > 1:
            out.append(f"frames differ within {seq}: {sorted(frames[seq])}")
    if trig_shas != {sha}:
        out.append(f"sha: trigger config_sha256 values {sorted(trig_shas)} != expected {sha!r}")
    if expect_seqs is not None and set(frames) != set(expect_seqs):
        out.append(f"sequences: got {sorted(frames)}, expected {sorted(set(expect_seqs))}")
    for key, n in sorted(seen.items()):
        if n > 1:
            out.append(f"duplicate rows x{n}: schedule={key[0]} phase={key[1]} seq={key[2]}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["G-0001", "G-0002", "G-0003", "proxy", "validity"])
    ap.add_argument("csv", nargs="+", type=Path,
                    help="gate modes: exactly one CSV; proxy/validity: one or more, concatenated")
    ap.add_argument("--sha", help="validity: expected trigger config sha256")
    ap.add_argument("--expect-seqs", nargs="+", help="validity: exact sequence set")
    a = ap.parse_args(argv)
    if a.mode.startswith("G-") and len(a.csv) != 1:
        ap.error(f"{a.mode} takes exactly one CSV")
    if a.mode == "validity":
        if a.sha is None:
            ap.error("validity requires --sha")
        v = validity_violations(a.csv, a.sha, a.expect_seqs)
        if v:
            print("\n".join(v))
            return 1
        print("validity ok")
        return 0
    if a.sha is not None or a.expect_seqs is not None:
        ap.error("--sha/--expect-seqs are only for validity")
    v = compute(a.mode, a.csv)
    if a.mode == "proxy":
        print(f"proxy_every_margin {v[0]!r}")
        print(f"proxy_rel_gain {v[1]!r}")
    else:
        print(repr(v[0]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
