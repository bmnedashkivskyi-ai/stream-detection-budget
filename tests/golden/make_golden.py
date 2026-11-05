"""Regenerate stride4_0032_40.txt from sdb/track.py as of commit 10aa45b.

Run from the repo root: .venv/bin/python tests/golden/make_golden.py
"""
import importlib.util, subprocess, sys, tempfile
from pathlib import Path

import numpy as np


def main():
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    src = subprocess.check_output(["git", "show", "10aa45b:sdb/track.py"], cwd=root, text=True)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "track_10aa45b.py"
        p.write_text(src)
        spec = importlib.util.spec_from_file_location("track_10aa45b", p)
        old = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = old
        spec.loader.exec_module(old)

    seq = "dancetrack0032"
    files = sorted((root / f"data/dancetrack/train1/{seq}/img1").glob("*.jpg"))[:40]
    dets = dict(np.load(root / f"runs/dets/train1/{seq}.npz"))
    rows, _ = old.run_sequence(files, dets, old.stride_schedule(4))
    old.write_mot(rows, root / "tests/golden/stride4_0032_40.txt")


if __name__ == "__main__":
    main()
