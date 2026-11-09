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
  model  str  (only for --model other than the default; the default's files have no such key)

--model (D9): resnet50_fpn_v2 (default, the expensive detector), mobilenet_v3_large_fpn
(the light carrier's detector) or mobilenet_v3_large_320_fpn; each with its COCO_V1 weights
and the weights' own transforms.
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
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_mobilenet_v3_large_320_fpn,
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn_v2,
)

COCO_PERSON = 1
MIN_SCORE = 0.05  # cache low scores too; the tracker applies its own threshold


DEFAULT_MODEL = "resnet50_fpn_v2"
MODELS = {
    "resnet50_fpn_v2": (fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights),
    "mobilenet_v3_large_fpn": (fasterrcnn_mobilenet_v3_large_fpn,
                               FasterRCNN_MobileNet_V3_Large_FPN_Weights),
    "mobilenet_v3_large_320_fpn": (fasterrcnn_mobilenet_v3_large_320_fpn,
                                   FasterRCNN_MobileNet_V3_Large_320_FPN_Weights),
}


def build_model(name: str, pretrained: bool = True):
    """Detector `name` with COCO_V1 weights (pretrained=False: random init, for tests) and
    box_score_thresh MIN_SCORE; returns (model, weights or None)."""
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}, choose from {sorted(MODELS)}")
    ctor, enum = MODELS[name]
    weights = enum.COCO_V1 if pretrained else None
    return ctor(weights=weights, weights_backbone=None, box_score_thresh=MIN_SCORE), weights


def load_model(device: str, name: str = DEFAULT_MODEL):
    model, weights = build_model(name)
    model.eval().to(device)
    return model, weights.transforms()


def enable_deterministic() -> None:
    import os
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def frame_paths(seq_dir: Path) -> list[Path]:
    paths = sorted((seq_dir / "img1").glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"no frames in {seq_dir / 'img1'}")
    return paths


@torch.inference_mode()
def detect_sequence(seq_dir: Path, out_path: Path, model, transform, device: str,
                    limit: int | None = None, model_name: str = DEFAULT_MODEL) -> None:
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
    np.savez(tmp, **saved_arrays(boxes, scores, frames, ms, len(paths), model_name))
    tmp.replace(out_path)  # complete file or nothing


def saved_arrays(boxes, scores, frames, ms, n_frames: int, model_name: str) -> dict:
    """The npz contents; the default model's files carry no `model` key (byte-identical to
    the caches made before --model existed)."""
    out = dict(boxes=np.concatenate(boxes).astype(np.float32).reshape(-1, 4),
               scores=np.concatenate(scores).astype(np.float32),
               frame=np.concatenate(frames),
               n_frames=np.int32(n_frames),
               ms_per_frame=np.asarray(ms, np.float32))
    if model_name != DEFAULT_MODEL:
        out["model"] = np.array(model_name)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="split dir holding sequence dirs")
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None, help="frames per sequence (smoke runs)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--deterministic", action="store_true",
                    help="torch.use_deterministic_algorithms(True) and cudnn deterministic "
                         "(OC-084 fallback; default off)")
    ap.add_argument("--model", choices=sorted(MODELS), default=DEFAULT_MODEL)
    a = ap.parse_args(argv)
    if a.deterministic:
        enable_deterministic()
    model, transform = load_model(a.device, a.model)
    for seq in a.seqs:
        dst = a.out / f"{seq}.npz"
        if dst.exists() and a.limit is None:
            print(f"skip {seq} (cached)", flush=True)
            continue
        t0 = time.time()
        detect_sequence(a.data / seq, dst, model, transform, a.device, a.limit, a.model)
        print(f"done {seq} in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
