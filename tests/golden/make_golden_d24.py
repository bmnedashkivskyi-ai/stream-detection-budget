"""Regenerate the D24 golden files (d24_off.*) of sdb.run_schedules without --eval-frames.

The files were made at commit 1aa650c, before --eval-frames existed; tests/test_d24_eval_frames.py checks
that the current code still writes the same CSV bytes, the same run-dir bytes and the same meta and
fingerprint (keys, and every value that does not depend on the temp path, the clock or the commit).
Run from the repo root: .venv/bin/python tests/golden/make_golden_d24.py
"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GOLD = Path(__file__).resolve().parent
VOLATILE_META = ("git_commit", "git_dirty", "argv", "utc_timestamp")
VOLATILE_FP = ("data", "dets", "code")


def snapshot(main, tmp: Path, seqs) -> dict:
    """Run sdb.run_schedules main (eval frames off) on the fixture in tmp; return the comparable outputs."""
    from sdb.run_schedules import meta_path
    out = tmp / "o.csv"
    rc = main(["--data", str(tmp), "--dets", str(tmp), "--seqs", *seqs, "--schedules", "every", "stride8",
               "--runs", str(tmp / "runs"), "--out", str(out), "--workers", "2", "--det-score", "0.6"])
    assert rc == 0
    runs = {str(p.relative_to(tmp / "runs")): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((tmp / "runs").rglob("*")) if p.is_file()}
    meta = json.loads(meta_path(out).read_text())
    fp = json.loads((tmp / "runs.state/fingerprint.json").read_text())
    state = sorted(str(p.relative_to(tmp / "runs.state")) for p in (tmp / "runs.state").rglob("*"))
    return {"csv": out.read_text(), "runs": runs,
            "meta_keys": sorted(meta), "meta": {k: v for k, v in meta.items() if k not in VOLATILE_META},
            "fingerprint_keys": sorted(fp), "fingerprint": {k: v for k, v in fp.items() if k not in VOLATILE_FP},
            "state_files": state}


def main():
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tests"))
    from conftest import _build
    from sdb.run_schedules import main as rs_main
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        seqs = _build(tmp, n_seq=2, n_frames=40)
        snap = snapshot(rs_main, tmp, seqs)
    (GOLD / "d24_off.csv").write_text(snap.pop("csv"))
    (GOLD / "d24_off.json").write_text(json.dumps(snap, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
