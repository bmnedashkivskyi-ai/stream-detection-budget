"""Compare two detection caches made by sdb.detect (duplicate-run check).

Ledger Ruling 2026-11-05 "Host CPU instability: every result-producing job
runs twice and must match": same per-frame box counts, max |Δbox| ≤ 0.01 px,
max |Δscore| ≤ 1e-4. Prints one line per sequence and exits 1 on any mismatch.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

BOX_TOL = 0.01
SCORE_TOL = 1e-4


def compare(a_path: Path, b_path: Path) -> tuple[bool, str]:
    a, b = np.load(a_path), np.load(b_path)
    if int(a["n_frames"]) != int(b["n_frames"]):
        return False, f"n_frames {int(a['n_frames'])} != {int(b['n_frames'])}"
    n = int(a["n_frames"])
    ca = np.bincount(a["frame"], minlength=n + 1)
    cb = np.bincount(b["frame"], minlength=n + 1)
    if not np.array_equal(ca, cb):
        bad = np.flatnonzero(ca != cb)
        return False, f"box counts differ on {len(bad)} frames, first {bad[:5].tolist()}"
    if not np.array_equal(a["frame"], b["frame"]):
        return False, "frame order differs"
    db = float(np.max(np.abs(a["boxes"] - b["boxes"]))) if len(a["boxes"]) else 0.0
    ds = float(np.max(np.abs(a["scores"] - b["scores"]))) if len(a["scores"]) else 0.0
    ok = db <= BOX_TOL and ds <= SCORE_TOL
    return ok, f"boxes={len(a['boxes'])} max_dbox={db!r} max_dscore={ds!r}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=Path, help="dir with <seq>.npz")
    ap.add_argument("b", type=Path, help="dir with <seq>.npz")
    ap.add_argument("--seqs", nargs="+", required=True)
    args = ap.parse_args(argv)
    all_ok = True
    for seq in args.seqs:
        ok, msg = compare(args.a / f"{seq}.npz", args.b / f"{seq}.npz")
        all_ok &= ok
        print(f"{'MATCH' if ok else 'MISMATCH'} {seq} {msg}", flush=True)
    print("dets check:", "ok" if all_ok else "FAILED", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
