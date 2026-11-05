"""Baseline-only curve: HOTA vs detector-call fraction for fixed strides.

No trigger rule is run here (Ledger 2026-11-05 Ruling "Accuracy margin vs
every-frame; call budget and stride margin wait for a baseline curve on
train"). Reads cached detections from sdb.detect, runs the chosen tracker
(--tracker lk|kalman) under each stride, scores with TrackEval, writes one CSV row per (stride, seq)
plus a COMBINED row per stride. Also writes <out>.meta.json (build_meta,
including "tracker").
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from sdb.evaluate import evaluate
from sdb.run_schedules import build_meta, meta_path
from sdb.track import run_sequence, stride_schedule, write_mot


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--dets", type=Path, required=True)
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--tracker", choices=["lk", "kalman"], default="lk")
    ap.add_argument("--strides", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="CSV")
    a = ap.parse_args(argv)

    raw_argv = list(sys.argv if argv is None else ["baseline_curve", *argv])
    for stale in (a.out, meta_path(a.out)):
        stale.unlink(missing_ok=True)
    rows_out = []
    for k in a.strides:
        trk_dir = a.runs / f"stride{k}"
        calls, frames = {}, {}
        for seq in a.seqs:
            t0 = time.time()
            files = sorted((a.data / seq / "img1").glob("*.jpg"))
            dets = dict(np.load(a.dets / f"{seq}.npz"))
            if int(dets["n_frames"]) != len(files):
                raise RuntimeError(f"{seq}: cached {dets['n_frames']} frames, found {len(files)}")
            if a.tracker == "kalman":
                from sdb.kalman import run_sequence_kf
                rows, n_calls = run_sequence_kf(files, dets, stride_schedule(k))
            else:
                rows, n_calls = run_sequence(files, dets, stride_schedule(k))
            write_mot(rows, trk_dir / f"{seq}.txt")
            calls[seq], frames[seq] = n_calls, len(files)
            print(f"stride {k} {seq}: {n_calls}/{len(files)} calls, {time.time() - t0:.0f}s",
                  flush=True)
        res = evaluate(a.data, trk_dir, frames)
        for seq in a.seqs + ["COMBINED_SEQ"]:
            c = sum(calls.values()) if seq == "COMBINED_SEQ" else calls[seq]
            n = sum(frames.values()) if seq == "COMBINED_SEQ" else frames[seq]
            rows_out.append({"stride": k, "seq": seq, "calls": c, "frames": n,
                             "call_frac": round(c / n, 4),
                             **{m: round(v, 3) for m, v in res[seq].items()}})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    mtmp = meta_path(a.out).with_suffix(".tmp")
    mtmp.write_text(json.dumps(build_meta(raw_argv, a.dets, a.seqs, "", a.tracker), indent=2) + "\n")
    mtmp.replace(meta_path(a.out))  # files land back to back
    tmp.replace(a.out)
    print(f"wrote {len(rows_out)} rows to {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
