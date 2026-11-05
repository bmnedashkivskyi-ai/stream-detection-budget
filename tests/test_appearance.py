import numpy as np
import pytest

from sdb import appearance
from sdb.appearance import AppUncSignal, Embedder, confidence


@pytest.fixture(scope="module")
def emb():
    return Embedder(device="cpu")


def _img(h=200, w=300, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_confidence_formula():
    cov = np.zeros((8, 8))
    cov[0, 0], cov[1, 1] = 9, 16
    assert abs(confidence(0.8, cov, 100) - 0.8 * np.exp(-0.05)) < 1e-9


def test_embedder_shape_and_norm(emb):
    out = emb(_img(), np.array([[10, 10, 80, 150], [100, 20, 250, 190]], float))
    assert out.shape == (2, 512) and out.dtype == np.float32
    assert np.allclose(np.linalg.norm(out, axis=1), 1, atol=1e-5)


def test_embedder_degenerate_and_empty(emb):
    boxes = np.array([[400, 400, 500, 500], [10, 10, 11, 90], [10, 10, 80, 150]], float)
    out = emb(_img(), boxes)
    assert out.shape == (3, 512)
    assert not out[0].any() and not out[1].any() and out[2].any()
    assert emb(_img(), np.zeros((0, 4))).shape == (0, 512)


def test_embedder_deterministic_same_process(emb):
    img, b = _img(), np.array([[10, 10, 80, 150], [100, 20, 250, 190]], float)
    assert np.array_equal(emb(img, b), emb(img, b))


def test_signal_zero_tracks():
    class Boom:
        def __call__(self, *a, **k):
            raise AssertionError("model called")
    sig = AppUncSignal(Boom())
    from pathlib import Path
    assert sig.on_frame(3, Path("/nonexistent.jpg"), []) == []


def test_signal_flow(tmp_path):
    import cv2
    from sdb.kalman import KTrack
    p = tmp_path / "a.jpg"
    cv2.imwrite(str(p), _img(seed=1))

    class Fake:
        def __call__(self, rgb, boxes):
            out = np.zeros((len(boxes), 512), np.float32)
            out[:, 0] = 1
            out[boxes[:, 0] > 1000] = 0     # degenerate-like row
            return out
    sig = AppUncSignal(Fake(), timing={})
    mean = np.array([100, 100, 0.5, 100, 0, 0, 0, 0.0])
    cov = np.zeros((8, 8)); cov[0, 0] = 9; cov[1, 1] = 16
    tr = KTrack(1, mean, cov)
    out = sig.on_frame(2, p, [tr])          # no reference yet -> 0
    assert out == [0.0]
    sig.on_match(2, p, [(tr, tr.box)])
    out = sig.on_frame(3, p, [tr])
    assert abs(out[0] - np.exp(-0.05)) < 1e-9
    assert len(sig.timing["embed_ms"]) == len(sig.timing["n_boxes"]) == 3


def test_timing_records_frame_and_separates_decode(tmp_path):
    import cv2
    from sdb.kalman import KTrack
    p = tmp_path / "a.jpg"
    cv2.imwrite(str(p), _img(seed=1))

    class Fake:
        def __call__(self, rgb, boxes):
            return np.ones((len(boxes), 512), np.float32)
    sig = AppUncSignal(Fake(), timing={})
    mean = np.array([100, 100, 0.5, 100, 0, 0, 0, 0.0])
    tr = KTrack(1, mean, np.eye(8))
    sig.on_frame(2, p, [tr])
    sig.on_match(2, p, [(tr, tr.box)])
    sig.on_frame(3, p, [tr])
    tm = sig.timing
    assert tm["t"] == [2, 2, 3]
    assert len(tm["embed_ms"]) == len(tm["decode_ms"]) == len(tm["t"])
    assert tm["decode_ms"][0] > 0          # first call at this path decodes
    assert tm["decode_ms"][1] < tm["decode_ms"][0] / 5   # cached frame: no decode
