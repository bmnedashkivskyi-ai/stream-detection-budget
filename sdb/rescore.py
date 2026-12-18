"""Score the tracker files of a run_schedules --eval-frames run (D24) again on the key frames, against another GT
tree, without re-running the tracker (D25: the visible-box key-frame GT).

python -m sdb.rescore --src CSV --runs DIR --eval-frames JSON --eval-gt DIR --out CSV

--src is the run_schedules CSV, --runs the run directory it was made from (<runs>/<schedule>[_p<phase>]/<seq>.txt).
One output row per source row, same columns and order (run_schedules.FIELDS); schedule, phase, seq, calls, frames and
config_sha256 are copied, the metric columns recomputed with the same code as run_schedules (keyframe_rows into a
temporary directory, TrackEval per run directory, run_schedules.metric_cells). Against the GT tree the source was
scored on, the output is the source CSV byte for byte.

<out>.meta.json = the source's meta with eval_gt_sha256 replaced by the new tree's {seq: sha256 of <seq>/gt/gt.txt},
plus rescored_from (sha256 of the source CSV), tracker_files_sha256 {"<run dir name>/<seq>": sha256},
rescore_argv and rescore_git_commit (HEAD at rescore time); the source's argv, git_commit, utc_timestamp kept.

Refused (exit 2, nothing written or removed; as run_schedules, an earlier --out and its meta are removed only once
the inputs are valid): the source meta has no eval_frames_sha256 or it differs from the sha256 of --eval-frames; a source row's
tracker file is missing; a source sequence absent from --eval-frames or --eval-gt, or a seqinfo.ini seqLength that is
not its key-frame count; a source CSV whose header is not FIELDS or that repeats a row.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

from sdb.run_schedules import (FIELDS, _git, _seq_length, _sha_file, evaluate_key_frames, meta_path, metric_cells,
                               run_dir)


def _refuse(msg: str) -> int:
    print(f"rescore: {msg}", file=sys.stderr)
    return 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="run_schedules CSV (scored with --eval-frames)")
    ap.add_argument("--runs", type=Path, required=True, help="the run directory the CSV was made from")
    ap.add_argument("--eval-frames", type=Path, required=True, help="the key frames JSON the source was scored on")
    ap.add_argument("--eval-gt", type=Path, required=True, help="GT tree <seq>/gt/gt.txt, seqinfo.ini seqLength K")
    ap.add_argument("--out", type=Path, required=True, help="CSV")
    a = ap.parse_args(argv)
    if a.out.resolve() in (a.src.resolve(), meta_path(a.src).resolve()):
        return _refuse("--out would overwrite the source")

    try:
        src_bytes = a.src.read_bytes()
        src_meta = json.loads(meta_path(a.src).read_text())
        kf_raw = a.eval_frames.read_bytes()
        kf = json.loads(kf_raw)
    except (OSError, ValueError) as e:
        return _refuse(str(e))
    want = src_meta.get("eval_frames_sha256") if isinstance(src_meta, dict) else None
    got = hashlib.sha256(kf_raw).hexdigest()
    if want != got:
        return _refuse(f"source meta eval_frames_sha256 {want} != sha256 of {a.eval_frames} {got}")
    with open(a.src, newline="") as fh:
        rd = csv.DictReader(fh)
        rows = list(rd)
    if rd.fieldnames != FIELDS:
        return _refuse(f"{a.src}: columns {rd.fieldnames} are not {FIELDS}")

    groups: dict = {}   # (schedule, phase) -> [seq], source order
    for r in rows:
        key, q = (r["schedule"], int(r["phase"])), r["seq"]
        if q in groups.setdefault(key, []):
            return _refuse(f"{a.src}: row {key[0]} {key[1]} {q} repeated")
        groups[key].append(q)
    seqs = list(dict.fromkeys(r["seq"] for r in rows))
    for q in seqs:
        if not isinstance(kf, dict) or q not in kf:
            return _refuse(f"--eval-frames has no sequence {q}")
        gt, ini = a.eval_gt / q / "gt/gt.txt", a.eval_gt / q / "seqinfo.ini"
        if not gt.is_file() or not ini.is_file():
            return _refuse(f"--eval-gt: {gt if not gt.is_file() else ini} missing")
        try:
            k_ini = _seq_length(ini)
        except (OSError, UnicodeDecodeError) as e:
            return _refuse(f"--eval-gt: {ini} unreadable: {e}")
        if k_ini != len(kf[q]):
            return _refuse(f"--eval-gt: {ini} seqLength {k_ini} != {len(kf[q])} key frames")
    missing = [run_dir(a.runs, s, p) / f"{q}.txt" for (s, p), qs in groups.items() for q in qs
               if not (run_dir(a.runs, s, p) / f"{q}.txt").is_file()]
    if missing:
        return _refuse("tracker file(s) missing: " + ", ".join(str(m) for m in missing))

    for stale in (a.out, meta_path(a.out)):   # only after validation
        stale.unlink(missing_ok=True)
    from sdb.evaluate import evaluate
    tracker_sha, cells = {}, {}
    for (s, p), qs in groups.items():
        rdir = run_dir(a.runs, s, p)
        for q in qs:
            tracker_sha[f"{rdir.name}/{q}"] = _sha_file(rdir / f"{q}.txt")
        res = evaluate_key_frames(evaluate, a.eval_gt, rdir, {q: kf[q] for q in qs})
        for q in qs:
            cells[(s, p, q)] = metric_cells(res[q])
        print(f"rescored {rdir.name}", flush=True)
    out_rows = [{**r, **cells[(r["schedule"], int(r["phase"]), r["seq"])]} for r in rows]

    meta = dict(src_meta)
    meta["eval_gt_sha256"] = {q: _sha_file(a.eval_gt / q / "gt/gt.txt") for q in seqs}
    meta["rescored_from"] = hashlib.sha256(src_bytes).hexdigest()
    meta["tracker_files_sha256"] = tracker_sha
    meta["rescore_argv"] = list(sys.argv if argv is None else ["rescore", *argv])   # as run_schedules' argv
    meta["rescore_git_commit"] = _git("rev-parse", "HEAD").strip()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp, mtmp = a.out.with_suffix(".tmp"), meta_path(a.out).with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out_rows)
    mtmp.write_text(json.dumps(meta, indent=2) + "\n")
    mtmp.replace(meta_path(a.out))   # files land back to back, as run_schedules
    tmp.replace(a.out)
    print(f"wrote {len(out_rows)} rows to {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
