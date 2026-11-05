"""Run the detector on every frame of a sequence once and cache the boxes.

Detector: torchvision fasterrcnn_resnet50_fpn_v2, COCO weights, person
class only (Ledger 2026-11-05 Ruling "Detector, tracker and licences").
A schedule (stride or trigger) later reads the cached boxes only on the
frames where it calls the detector, so detector calls are counted exactly
and GPU work is done once per sequence.

Output: <out_dir>/<seq>.npz with
  boxes  float32 (N, 4)  x1, y1, x2, y2 in pixels
  scores float32 (N,)
  frame  int32   (N,)    1-based frame index
  n_frames int, ms_per_frame float32 (n_frames,) wall time per detector call
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.io import decode_jpeg, read_file
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)

COCO_PERSON = 1
MIN_SCORE = 0.05  # cache low scores too; the tracker applies its own threshold


def load_model(device: str):
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=MIN_SCORE)
    model.eval().to(device)
    return model, weights.transforms()


def frame_paths(seq_dir: Path) -> list[Path]:
    paths = sorted((seq_dir / "img1").glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"no frames in {seq_dir / 'img1'}")
    return paths


@torch.inference_mode()
def detect_sequence(seq_dir: Path, out_path: Path, model, transform, device: str,
                    limit: int | None = None) -> None:
    paths = frame_paths(seq_dir)
    if limit:
        paths = paths[:limit]
    boxes, scores, frames, ms = [], [], [], []
    for i, p in enumerate(paths, start=1):
        img = decode_jpeg(read_file(str(p)), device=device)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model([transform(img)])[0]
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        ms.append((time.perf_counter() - t0) * 1000.0)
        keep = out["labels"] == COCO_PERSON
        b = out["boxes"][keep].float().cpu().numpy()
        s = out["scores"][keep].float().cpu().numpy()
        boxes.append(b)
        scores.append(s)
        frames.append(np.full(len(s), i, np.int32))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez(tmp,
             boxes=np.concatenate(boxes).astype(np.float32).reshape(-1, 4),
             scores=np.concatenate(scores).astype(np.float32),
             frame=np.concatenate(frames),
             n_frames=np.int32(len(paths)),
             ms_per_frame=np.asarray(ms, np.float32))
    tmp.replace(out_path)  # complete file or nothing


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="split dir holding sequence dirs")
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None, help="frames per sequence (smoke runs)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    model, transform = load_model(a.device)
    for seq in a.seqs:
        dst = a.out / f"{seq}.npz"
        if dst.exists() and a.limit is None:
            print(f"skip {seq} (cached)", flush=True)
            continue
        t0 = time.time()
        detect_sequence(a.data / seq, dst, model, transform, a.device, a.limit)
        print(f"done {seq} in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
