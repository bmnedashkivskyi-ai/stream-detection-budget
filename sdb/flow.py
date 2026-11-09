"""RAFT-small optical-flow cache for the D8 carrier, and the A/B compare.

compute: for each sequence, flow from frame t-1 to frame t (t = 2..n) with torchvision
raft_small (Raft_Small_Weights.C_T_V2, its own transforms), RGB frames resized by
--scale (cv2 INTER_AREA), `--updates` refinement iterations, CUDA fp32, torch.no_grad,
deterministic algorithms (CUBLAS_WORKSPACE_CONFIG=:4096:8, cudnn deterministic, no
benchmark). torchvision's RAFT needs height and width divisible by 8: the frame pair is
padded at the bottom/right by edge replication and the flow is cropped back, so the cache
has exactly the scaled frame size.

Output: <out>/<seq>.npy float16 (n - 1, 2, H, W), channel 0 = dx, channel 1 = dy in pixels
at the flow scale; index t - 2 holds the flow into frame t. <out>/<seq>.timing.json has the
GPU-synchronised ms per frame pair (pad + normalise + RAFT forward; JPEG decode and
resize excluded) and peak GPU memory.

compare: max |A - B| over all values per sequence must be <= --tol (default 0.01 px);
exit 1 on any mismatch, missing file or shape difference. Note: float16 steps are 0.0156 px
at |flow| in [16, 32), so the 0.01 tolerance is below one float16 step there and only
bit-identical values pass at large flows (the check is effectively exact for those).

Usage: python -m sdb.flow compute --data DIR --seqs S... --out DIR [--scale 0.5]
                                  [--updates 12] [--limit N]
       python -m sdb.flow compare DIR_A DIR_B --seqs S... [--tol 0.01]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

TOL = 0.01


def cache_dir_name(scale: float, updates: int) -> str:
    return f"s{float(scale)}_u{int(updates)}"


def _load_rgb(path: Path, scale: float) -> np.ndarray:
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(path)
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img[:, :, ::-1])


def _setup_determinism() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before CUDA initialises
    import torch
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_model(device: str):
    import torch  # noqa: F401
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
    weights = Raft_Small_Weights.C_T_V2
    model = raft_small(weights=weights).eval().to(device)
    return model, weights.transforms()


def compute_sequence(frame_files: list[Path], out_path: Path, model, transform, device: str,
                     scale: float, updates: int, limit: int | None = None) -> dict:
    """Write <out_path> (.npy) and its .timing.json; returns the timing dict."""
    import torch
    import torch.nn.functional as F
    files = frame_files[:limit] if limit else frame_files
    if len(files) < 2:
        raise ValueError("need at least 2 frames")
    cuda = device.startswith("cuda")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".tmp.npy")
    arr = None
    ms = []

    def to_gpu(p):
        return torch.from_numpy(_load_rgb(p, scale)).permute(2, 0, 1).unsqueeze(0).to(device)

    prev = to_gpu(files[0])
    with torch.no_grad():
        for k, p in enumerate(files[1:]):
            cur = to_gpu(p)
            H, W = cur.shape[-2:]
            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            a, b = transform(prev, cur)
            ph, pw = (-H) % 8, (-W) % 8
            if ph or pw:
                a = F.pad(a, (0, pw, 0, ph), mode="replicate")
                b = F.pad(b, (0, pw, 0, ph), mode="replicate")
            fl = model(a, b, num_flow_updates=updates)[-1][:, :, :H, :W]
            if cuda:
                torch.cuda.synchronize()
            ms.append((time.perf_counter() - t0) * 1000.0)
            if arr is None:
                arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16,
                                                shape=(len(files) - 1, 2, H, W))
            arr[k] = fl[0].float().cpu().numpy().astype(np.float16)
            prev = cur
    arr.flush()
    del arr
    tmp.replace(out_path)
    info = {"seq": out_path.stem, "scale": scale, "updates": updates, "pairs": len(ms),
            "ms_per_pair": ms, "mean_ms": float(np.mean(ms)), "median_ms": float(np.median(ms)),
            "peak_gpu_mem_mb": (torch.cuda.max_memory_allocated() / 2**20) if cuda else 0.0,
            "limit": limit}
    out_path.with_name(out_path.stem + ".timing.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


def compare_dirs(dir_a: Path, dir_b: Path, seqs: list[str], tol: float = TOL) -> list[tuple]:
    """[(seq, max |A - B|, ok)] per sequence; a missing file or a shape difference gives
    (seq, inf, False)."""
    res = []
    for q in seqs:
        pa, pb = Path(dir_a) / f"{q}.npy", Path(dir_b) / f"{q}.npy"
        if not (pa.is_file() and pb.is_file()):
            res.append((q, float("inf"), False))
            continue
        a, b = np.load(pa, mmap_mode="r"), np.load(pb, mmap_mode="r")
        if a.shape != b.shape:
            res.append((q, float("inf"), False))
            continue
        m = 0.0
        for i in range(0, len(a), 16):
            d = np.abs(np.asarray(a[i:i + 16], np.float32) - np.asarray(b[i:i + 16], np.float32))
            m = max(m, float(d.max())) if not np.isnan(d).any() else float("nan")
            if m != m:
                break
        res.append((q, m, bool(m <= tol)))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compute")
    c.add_argument("--data", type=Path, required=True)
    c.add_argument("--seqs", nargs="+", required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--scale", type=float, default=0.5)
    c.add_argument("--updates", type=int, default=12)
    c.add_argument("--limit", type=int, help="use only the first N frames (smoke)")
    c.add_argument("--device", default="cuda")
    k = sub.add_parser("compare")
    k.add_argument("dir_a", type=Path)
    k.add_argument("dir_b", type=Path)
    k.add_argument("--seqs", nargs="+", required=True)
    k.add_argument("--tol", type=float, default=TOL)
    a = ap.parse_args(argv)
    if a.cmd == "compare":
        bad = 0
        for q, m, ok in compare_dirs(a.dir_a, a.dir_b, a.seqs, a.tol):
            print(f"{'MATCH' if ok else 'MISMATCH'} {q} max_abs_diff {m!r}")
            bad += not ok
        return 1 if bad else 0
    if len(set(a.seqs)) != len(a.seqs):
        ap.error("duplicate names in --seqs")
    _setup_determinism()
    model, transform = load_model(a.device)
    for q in a.seqs:
        files = sorted((a.data / q / "img1").glob("*.jpg"))
        if not files:
            raise FileNotFoundError(f"no frames in {a.data / q / 'img1'}")
        info = compute_sequence(files, a.out / f"{q}.npy", model, transform, a.device,
                                a.scale, a.updates, a.limit)
        print(f"{q}: {info['pairs']} pairs, {info['mean_ms']:.1f} ms/pair, "
              f"peak {info['peak_gpu_mem_mb']:.0f} MiB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
