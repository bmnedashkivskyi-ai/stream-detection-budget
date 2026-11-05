"""ResNet-18 appearance embedding and the per-track confidence signal.

The signal only reads tracks and frames; it never changes tracking (OC-004).
conf = app * exp(-unc), app = cos(e_pred, e_ref), unc = sqrt(P00 + P11) / h.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torchvision  # noqa: E402

CROP_HW = (256, 128)
MIN_SIDE = 2
STALE_FRAMES = 1024   # drop references not refreshed for this many frames


CPU_THREADS = 4


class Embedder:
    def __init__(self, device: str = "cuda") -> None:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        self.device = torch.device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(CPU_THREADS)  # fixed, so the CPU fallback is deterministic
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
        m = torchvision.models.resnet18(weights=w)
        m.fc = torch.nn.Identity()
        self.model = m.eval().to(self.device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, rgb: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
        out = np.zeros((len(boxes), 512), np.float32)
        if len(boxes) == 0:
            return out
        H, W = rgb.shape[:2]
        crops, idx = [], []
        for i, b in enumerate(boxes):
            if not np.all(np.isfinite(b)):
                continue
            x1, y1 = max(0, int(np.floor(b[0]))), max(0, int(np.floor(b[1])))
            x2, y2 = min(W, int(np.ceil(b[2]))), min(H, int(np.ceil(b[3])))
            if x2 - x1 < MIN_SIDE or y2 - y1 < MIN_SIDE:
                continue
            c = torch.from_numpy(np.ascontiguousarray(rgb[y1:y2, x1:x2])).to(self.device)
            c = c.permute(2, 0, 1).unsqueeze(0).float() / 255.0
            crops.append(F.interpolate(c, size=CROP_HW, mode="bilinear",
                                       align_corners=False))
            idx.append(i)
        if not crops:
            return out
        x = (torch.cat(crops) - self.mean) / self.std
        e = F.normalize(self.model(x), dim=1)
        out[idx] = e.float().cpu().numpy()
        return out


def confidence(app: float, cov: np.ndarray, h: float) -> float:
    unc = float(np.sqrt(cov[0, 0] + cov[1, 1]) / h)
    return float(app * np.exp(-unc))


class AppUncSignal:
    def __init__(self, embedder, timing: dict | None = None) -> None:
        self.embedder = embedder
        self.timing = timing
        self.refs: dict[int, tuple[np.ndarray, int]] = {}   # tid -> (embedding, frame t)
        self._path: Path | None = None
        self._rgb: np.ndarray | None = None

    def _frame(self, path: Path) -> np.ndarray:
        if self._path != path:
            img = cv2.imread(str(path))
            if img is None:
                raise FileNotFoundError(path)
            self._rgb, self._path = cv2.cvtColor(img, cv2.COLOR_BGR2RGB), path
        return self._rgb

    def _embed(self, t: int, path: Path, boxes: np.ndarray) -> np.ndarray:
        """decode_ms: frame read (0 if cached); embed_ms: crop + embedder call
        only, synchronised on CUDA. One entry per call, tagged with frame t."""
        t0 = time.perf_counter()
        rgb = self._frame(path)
        t1 = time.perf_counter()
        e = self.embedder(rgb, boxes)
        if self.timing is not None:
            dev = getattr(self.embedder, "device", None)
            if dev is not None and dev.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            tm = self.timing
            tm.setdefault("t", []).append(t)
            tm.setdefault("decode_ms", []).append((t1 - t0) * 1e3)
            tm.setdefault("embed_ms", []).append((t2 - t1) * 1e3)
            tm.setdefault("n_boxes", []).append(len(boxes))
        return e

    def on_frame(self, t: int, frame_path: Path, tracks: list) -> list[float]:
        if not tracks:
            return []
        e = self._embed(t, frame_path, np.stack([tr.box for tr in tracks]))
        confs = []
        for tr, ep in zip(tracks, e):
            ref = self.refs.get(tr.tid)
            app = 0.0
            if ref is not None and ep.any() and ref[0].any():
                app = float(ep @ ref[0])
            confs.append(confidence(app, tr.cov, float(tr.mean[3])))
        return confs

    def on_match(self, t: int, frame_path: Path, pairs: list) -> None:
        if not pairs:
            return
        e = self._embed(t, frame_path, np.stack([np.asarray(b, np.float64) for _, b in pairs]))
        for (tr, _), ei in zip(pairs, e):
            self.refs[tr.tid] = (ei, t)
        for tid in [k for k, (_, ts) in self.refs.items() if t - ts > STALE_FRAMES]:
            del self.refs[tid]


class AppSignal(AppUncSignal):
    """D3: conf = app = cos(e_now, e_ref) of the track's current box against the
    detection box at its last match; 0.0 without a reference or on a zero
    embedding (degenerate or off-image box). Never touches tracking."""

    def on_frame(self, t: int, frame_path: Path, tracks: list) -> list[float]:
        if not tracks:
            return []
        e = self._embed(t, frame_path, np.stack([tr.box for tr in tracks]))
        confs = []
        for tr, ep in zip(tracks, e):
            ref = self.refs.get(tr.tid)
            app = 0.0
            if ref is not None and ep.any() and ref[0].any():
                app = float(ep @ ref[0])
            confs.append(app)
        return confs
