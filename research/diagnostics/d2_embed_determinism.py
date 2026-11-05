"""D2 Task 4 Step 1 (OC-014): embed the detection crops (score >= 0.5) of the
first 50 frames of a dev sequence and save the stacked embeddings, so two
separate processes can be compared byte for byte with cmp.

Usage: python -m research.diagnostics.d2_embed_determinism OUT.npy [--device cuda]
(run as a file: .venv/bin/python research/diagnostics/d2_embed_determinism.py OUT.npy)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sdb.appearance import Embedder  # noqa: E402

SEQ = "dancetrack0006"
N_FRAMES = 50


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    files = sorted((root / "data/dancetrack/train1" / SEQ / "img1").glob("*.jpg"))[:N_FRAMES]
    z = np.load(root / "runs/dets/train1" / f"{SEQ}.npz")
    emb = Embedder(a.device)
    outs = []
    for t, f in enumerate(files, start=1):
        keep = (z["frame"] == t) & (z["scores"] >= 0.5)
        rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        outs.append(emb(rgb, z["boxes"][keep]))
    arr = np.concatenate(outs)
    np.save(a.out, arr)
    print(f"{len(files)} frames, {arr.shape[0]} crops -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
