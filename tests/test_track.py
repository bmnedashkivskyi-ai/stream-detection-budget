from pathlib import Path

import numpy as np
import pytest

from sdb.track import FrameState, run_sequence, stride_schedule, write_mot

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


class _Stub:
    def __init__(self, val=0.0):
        self.val, self.frames, self.matches, self.tracks = val, [], [], []

    def on_frame(self, t, path, tracks):
        self.frames.append(t)
        self.tracks.append([tr.tid for tr in tracks])
        return [self.val] * len(tracks)

    def on_match(self, t, path, pairs):
        self.matches.append((t, [(tr.tid, np.asarray(b).copy()) for tr, b in pairs]))


@needs_data
def test_signal_none_byte_identical():
    files, dets = _first_frames()
    a, na = run_sequence(files, dets, stride_schedule(16))
    b, nb = run_sequence(files, dets, stride_schedule(16), signal=_Stub(0.0))
    c, nc = run_sequence(files, dets, stride_schedule(16), timing={})
    assert a == b == c and na == nb == nc == 3
    assert len(a) > 0


def test_timing_flow_ms_one_entry_per_frame(tmp_path):
    files, dets = _synthetic(tmp_path)
    tm = {}
    run_sequence(files, dets, stride_schedule(4), timing=tm)
    assert len(tm["flow_ms"]) == len(files)
    assert all(np.isfinite(v) and v >= 0 for v in tm["flow_ms"])


def _synthetic(tmp_path, n=8):
    import cv2
    files = []
    for i in range(1, n + 1):
        p = tmp_path / f"{i:08d}.jpg"
        img = np.zeros((80, 100), np.uint8)
        img[10:40, 10 + i:30 + i] = 200
        cv2.imwrite(str(p), img)
        files.append(p)
    a, b = [10, 10, 30, 40], [60, 10, 90, 40]
    dets = {"boxes": np.array([a, b, a, [5, 50, 25, 70]], np.float32),
            "scores": np.array([0.9, 0.9, 0.9, 0.9]),
            "frame": np.array([1, 1, 5, 5])}
    return files, dets


def test_signal_call_order(tmp_path):
    files, dets = _synthetic(tmp_path)
    stub = _Stub(0.3)
    seen = {}

    def sched(st):
        seen[st.frame] = st.track_confs
        return st.frame == 5

    run_sequence(files, dets, sched, signal=stub)
    assert stub.frames == list(range(2, 9))          # never frame 1
    assert [t for t, _ in stub.matches] == [1, 5]
    # frame 1: two new tracks; frame 5: A matched, new track 3 (B unmatched, misses=1)
    assert [tid for tid, _ in stub.matches[0][1]] == [1, 2]
    assert sorted(tid for tid, _ in stub.matches[1][1]) == [1, 3]
    for b in (x for _, p in stub.matches for _, x in p):
        assert b.shape == (4,)
    assert stub.tracks[0] == [1, 2]                  # frame 2: both reported
    assert stub.tracks[6] == [1, 3]                  # frame 8: B (misses=1) excluded
    assert seen[5] == [0.3, 0.3]                     # schedule sees the signal's confs


def test_signal_not_called_on_match_without_pairs(tmp_path):
    files, dets = _synthetic(tmp_path)
    dets = {"boxes": dets["boxes"][:2], "scores": dets["scores"][:2],
            "frame": np.array([1, 1])}
    stub = _Stub()
    run_sequence(files, dets, lambda st: st.frame == 4, signal=stub)
    assert [t for t, _ in stub.matches] == [1]       # frame 4 call: no dets, no pairs


@needs_data
def test_framestate_n_frames():
    files, dets = _first_frames(12)
    seen = []
    run_sequence(files, dets, lambda st: seen.append(st.n_frames) or False)
    assert seen == [12] * 11
    assert FrameState(frame=2, frames_since_call=0).n_frames == 0


def test_track_ids_align_with_boxes(tmp_path):
    files, dets = _synthetic(tmp_path)
    seen = {}
    run_sequence(files, dets, lambda st: seen.setdefault(st.frame, st) and st.frame == 5)
    assert FrameState(frame=2, frames_since_call=0).track_ids == []
    assert seen[2].track_ids == [1, 2]
    assert seen[8].track_ids == [1, 3]               # B (misses=1) excluded, new track 3
    for s in seen.values():
        assert len(s.track_ids) == len(s.track_boxes) == len(s.track_confs)
        assert all(isinstance(i, int) for i in s.track_ids)
