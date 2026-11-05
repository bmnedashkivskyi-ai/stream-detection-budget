import numpy as np
import pytest

W, H = 96, 64


def _build(root, n_seq=2, n_frames=40):
    import cv2
    names = []
    for s in range(n_seq):
        name = f"seq{s + 1:02d}"
        names.append(name)
        d = root / name
        (d / "img1").mkdir(parents=True)
        (d / "gt").mkdir()
        (d / "seqinfo.ini").write_text(
            f"[Sequence]\nname={name}\nimDir=img1\nframeRate=20\nseqLength={n_frames}\n"
            f"imWidth={W}\nimHeight={H}\nimExt=.jpg\n")
        rng = np.random.default_rng(s)
        gt, boxes, scores, frame = [], [], [], []
        for t in range(1, n_frames + 1):
            img = rng.integers(0, 40, (H, W, 3), dtype=np.uint8)
            for k in range(3):
                x, y, w, h = 8 + 28 * k + 0.2 * t, 10 + 0.1 * t, 14, 30
                img[int(y):int(y + h), int(x):int(x + w)] = (60 + 60 * k, 200 - 50 * k, 90)
                gt.append(f"{t},{k + 1},{x:.2f},{y:.2f},{w},{h},1,1,1")
                boxes.append([x + 0.5, y + 0.5, x + w + 0.5, y + h + 0.5])
                scores.append(0.9)
                frame.append(t)
            cv2.imwrite(str(d / "img1" / f"{t:08d}.jpg"), img)
        (d / "gt" / "gt.txt").write_text("\n".join(gt) + "\n")
        np.savez(root / f"{name}.npz", boxes=np.array(boxes, np.float32),
                 scores=np.array(scores, np.float32), frame=np.array(frame, np.int32),
                 n_frames=np.int32(n_frames), ms_per_frame=np.zeros(n_frames, np.float32))
    return names


@pytest.fixture
def make_dataset():
    return _build
