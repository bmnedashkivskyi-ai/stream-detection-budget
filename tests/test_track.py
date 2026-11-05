from pathlib import Path

import numpy as np
import pytest

from sdb.track import run_sequence, stride_schedule, write_mot

ROOT = Path(__file__).resolve().parents[1]
SEQ = "dancetrack0032"
IMG_DIR = ROOT / f"data/dancetrack/train1/{SEQ}/img1"
DETS = ROOT / f"runs/dets/train1/{SEQ}.npz"
GOLDEN = ROOT / "tests/golden/stride4_0032_40.txt"

needs_data = pytest.mark.skipif(not (IMG_DIR.is_dir() and DETS.is_file()),
                                reason="dancetrack0032 data or cached detections absent")


def _first_frames(n=40):
    return sorted(IMG_DIR.glob("*.jpg"))[:n], dict(np.load(DETS))


def test_stride_phase_calls():
    sched = stride_schedule(16, phase=3)
    called = [t for t in range(1, 41)
              if t == 1 or sched(type("S", (), {"frame": t})())]
    assert called == [1, 4, 20, 36]


@needs_data
def test_framestate_only_reported_tracks():
    files, dets = _first_frames()
    seen = []

    def rec(st):
        seen.append(st)
        return st.frame % 5 == 0

    run_sequence(files, dets, rec)
    assert len(seen) == 39  # frame 1 is always called, schedule not consulted
    assert any(len(s.track_confs) > 0 for s in seen)
    for s in seen:
        n = len(s.track_confs)
        assert s.track_boxes.shape == (n, 4) and s.track_boxes.dtype == np.float32
        assert len(s.track_fb) == n
        assert len(s.image_size) == 2 and min(s.image_size) > 0
        for fb in s.track_fb:
            assert isinstance(fb, np.ndarray)


@needs_data
def test_stride_output_unchanged(tmp_path):
    files, dets = _first_frames()
    rows, _ = run_sequence(files, dets, stride_schedule(4))
    out = tmp_path / "out.txt"
    write_mot(rows, out)
    assert out.read_text() == GOLDEN.read_text()


def test_framestate_excludes_missed_tracks(tmp_path, monkeypatch):
    import cv2
    from sdb import track

    files = []
    for i in range(1, 6):
        p = tmp_path / f"{i:08d}.jpg"
        cv2.imwrite(str(p), np.zeros((80, 100), np.uint8))
        files.append(p)
    a, b = [10, 10, 30, 40], [60, 10, 90, 40]
    dets = {"boxes": np.array([a, b, a], np.float32),
            "scores": np.array([0.9, 0.9, 0.9]),
            "frame": np.array([1, 1, 3])}  # frame 3 call sees only A: B gets misses=1
    monkeypatch.setattr(track, "flow_box",
                        lambda prev, cur, box, s=track.FLOW_SCALE:
                        (box.copy(), 0.77, np.zeros(track.GRID ** 2, np.float32)))
    seen = {}

    def sched(st):
        seen[st.frame] = st
        return st.frame == 3

    rows, n_calls = track.run_sequence(files, dets, sched)
    assert n_calls == 2
    assert len(seen[2].track_confs) == 2          # both tracks live and reported
    assert len(seen[4].track_confs) == 1          # B (misses=1) is excluded
    assert len(seen[4].track_fb) == 1 and len(seen[4].track_boxes) == 1
    np.testing.assert_allclose(seen[4].track_boxes[0], a)
    assert image_size_ok(seen[4])


def image_size_ok(st):
    return st.image_size == (100, 80)
