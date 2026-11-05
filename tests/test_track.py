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
