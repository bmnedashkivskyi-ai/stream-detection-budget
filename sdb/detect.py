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
--model rtdetr_r50vd (D23): transformers RTDetrForObjectDetection with its own
RTDetrImageProcessor, PekingU/rtdetr_r50vd at the pinned revision, fp32 with TF32 off;
post-processed with threshold MIN_SCORE to the original (height, width): it keeps scores > MIN_SCORE
(strict, as transformers' post_process_object_detection; not >=); boxes clipped to the frame,
person = the checkpoint's own id2label "person" id.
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
# D23: Hugging Face RT-DETR (Ledger 2026-12-08 Ruling "Goal 17 detector"), not in MODELS
RTDETR = "rtdetr_r50vd"
RTDETR_REPO = "PekingU/rtdetr_r50vd"
RTDETR_REVISION = "df939e661d8c52e80608d1ec566561aabd25a4e7"
MODEL_CHOICES = sorted([*MODELS, RTDETR])


def build_model(name: str, pretrained: bool = True):
    """Detector `name` with COCO_V1 weights (pretrained=False: random init, for tests) and
    box_score_thresh MIN_SCORE; returns (model, weights or None)."""
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}, choose from {sorted(MODELS)}")
    ctor, enum = MODELS[name]
    weights = enum.COCO_V1 if pretrained else None
    return ctor(weights=weights, weights_backbone=None, box_score_thresh=MIN_SCORE), weights


def person_label_id(config) -> int:
    """The checkpoint's own class id whose label is "person" (not torchvision's 1)."""
    ids = [int(k) for k, v in config.id2label.items() if v == "person"]
    if len(ids) != 1:
        raise ValueError(f"id2label has {len(ids)} 'person' entries, want 1")
    return ids[0]


class RTDetrDetector:
    """RT-DETR on one uint8 CHW CPU frame -> person (boxes, scores) at full resolution; scores > MIN_SCORE
    only (strict: transformers' post-processing drops a score equal to the threshold).

    The constructor sets the process-global flags torch.backends.cuda.matmul.allow_tf32 and
    torch.backends.cudnn.allow_tf32 to False (fp32 inference); they stay off for the process."""

    def __init__(self, model, processor, device: str):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.model = model.float().eval().to(device)
        self.processor = processor
        self.device = device
        self.person = person_label_id(model.config)

    def __call__(self, img):
        h, w = int(img.shape[-2]), int(img.shape[-1])
        pix = self.processor(images=img, return_tensors="pt")["pixel_values"]
        out = self.model(pixel_values=pix.to(self.device, torch.float32))
        r = self.processor.post_process_object_detection(out, threshold=MIN_SCORE,
                                                         target_sizes=[(h, w)])[0]
        keep = r["labels"] == self.person
        b = r["boxes"][keep].float().cpu().numpy()
        b[:, 0::2] = b[:, 0::2].clip(0, w)
        b[:, 1::2] = b[:, 1::2].clip(0, h)
        return b, r["scores"][keep].float().cpu().numpy()


def load_rtdetr(device: str) -> RTDetrDetector:
    from transformers import RTDetrForObjectDetection, RTDetrImageProcessor
    model = RTDetrForObjectDetection.from_pretrained(RTDETR_REPO, revision=RTDETR_REVISION,
                                                     torch_dtype=torch.float32)
    proc = RTDetrImageProcessor.from_pretrained(RTDETR_REPO, revision=RTDETR_REVISION)
    return RTDetrDetector(model, proc, device)


def load_model(device: str, name: str = DEFAULT_MODEL):
    if name == RTDETR:
        return load_rtdetr(device), None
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
    hf = isinstance(model, RTDetrDetector)  # its processor works on host frames
    boxes, scores, frames, ms = [], [], [], []
    for i, p in enumerate(paths, start=1):
        img = decode_jpeg(read_file(str(p)), device="cpu" if hf else device)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if hf:
            b, s = model(img)  # person only, post-processed, on host
        else:
            out = model([transform(img)])[0]
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        ms.append((time.perf_counter() - t0) * 1000.0)
        if not hf:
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
    ap.add_argument("--model", choices=MODEL_CHOICES, default=DEFAULT_MODEL)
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
