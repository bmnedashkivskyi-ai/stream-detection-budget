import json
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


# ---- D8: dense-flow box step, carrier config, run_sequence carrier ----
from sdb.track import (CARRIER_KEYS, flow_box_dense, parse_carrier_config)  # noqa: E402


def _box():
    return np.array([20, 10, 60, 50], np.float32)


def test_dense_zero_flow_box_unchanged():
    for agg in ("median", "trimmed"):
        for se in (True, False):
            nb, conf, fb = flow_box_dense(np.zeros((2, 32, 48), np.float32), _box(), 0.5, 0.8, se, agg)
            assert np.array_equal(nb, _box()) and conf == 1.0 and len(fb) == 0


def test_dense_uniform_flow_moves_by_flow_over_scale():
    f = np.zeros((2, 32, 48), np.float32)
    f[0], f[1] = 1.5, -0.5            # dx, dy at scale 0.5
    for agg in ("median", "trimmed"):
        nb, _, _ = flow_box_dense(f, _box(), 0.5, 0.8, True, agg)
        assert np.allclose(nb, _box() + np.array([3.0, -1.0, 3.0, -1.0]), atol=1e-4)


def test_dense_scale_est_expands_with_dilating_flow():
    ys, xs = np.mgrid[0:32, 0:48].astype(np.float32)
    f = np.stack([0.1 * (xs - 20), 0.1 * (ys - 15)])   # x' = 1.1 x about a centre
    nb, _, _ = flow_box_dense(f, _box(), 0.5, 0.8, True, "median")
    assert (nb[2] - nb[0]) == pytest.approx(40 * 1.1, rel=1e-3)
    nb2, _, _ = flow_box_dense(f, _box(), 0.5, 0.8, False, "median")
    assert (nb2[2] - nb2[0]) == pytest.approx(40, rel=1e-4)


def test_dense_tiny_box_stays_put_and_border_clamped():
    f = np.ones((2, 32, 48), np.float32)
    tiny = np.array([10, 10, 11, 30], np.float32)       # 0.5 px wide at scale 0.5
    assert np.array_equal(flow_box_dense(f, tiny, 0.5, 0.8, True, "median")[0], tiny)
    edge = np.array([-30, -30, 10, 10], np.float32)      # samples outside the map: clamped, no error
    nb, _, _ = flow_box_dense(f, edge, 0.5, 0.8, False, "median")
    assert np.allclose(nb, edge + 2.0, atol=1e-4)


def test_dense_trimmed_ignores_outliers():
    f = np.zeros((2, 32, 48), np.float32)
    f[0, 8:12, 10:30] = 50.0                              # a strip of outliers
    nb, _, _ = flow_box_dense(f, _box(), 0.5, 0.8, False, "trimmed")
    assert abs(nb[0] - _box()[0]) < 6


def _cfg(**kw):
    c = dict(carrier="raft", flow_scale=0.5, num_flow_updates=12, inner=0.8,
             scale_est=True, agg="median")
    c.update(kw)
    return c


def _write_cfg(tmp_path, **kw):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(_cfg(**kw)))
    return p


def test_carrier_config_parses(tmp_path):
    cfg, sha = parse_carrier_config(_write_cfg(tmp_path))
    assert cfg == _cfg() and len(sha) == 64 and set(cfg) == set(CARRIER_KEYS)


@pytest.mark.parametrize("bad", [dict(carrier="lk"), dict(flow_scale=0.7), dict(num_flow_updates=0),
                                 dict(num_flow_updates=1.5), dict(inner=0.0), dict(inner=1.2),
                                 dict(scale_est=1), dict(agg="mean"), dict(extra=1)])
def test_carrier_config_rejects(tmp_path, bad):
    with pytest.raises(ValueError):
        parse_carrier_config(_write_cfg(tmp_path, **bad))


def test_carrier_config_missing_key_rejected(tmp_path):
    p = tmp_path / "c.json"
    c = _cfg()
    del c["inner"]
    p.write_text(json.dumps(c))
    with pytest.raises(ValueError):
        parse_carrier_config(p)


def test_lk_carrier_explicit_identical_to_default(make_dataset, tmp_path):
    names = make_dataset(tmp_path, n_seq=1, n_frames=12)
    files = sorted((tmp_path / names[0] / "img1").glob("*.jpg"))
    dets = dict(np.load(tmp_path / f"{names[0]}.npz"))
    a = run_sequence(files, dets, stride_schedule(4))
    b = run_sequence(files, dets, stride_schedule(4), carrier="lk")
    assert a == b


def test_raft_wrong_length_cache_raises_before_tracking(make_dataset, tmp_path):
    names = make_dataset(tmp_path, n_seq=1, n_frames=12)
    files = sorted((tmp_path / names[0] / "img1").glob("*.jpg"))
    dets = dict(np.load(tmp_path / f"{names[0]}.npz"))
    calls = []
    sched = lambda st: calls.append(st.frame) or False  # noqa: E731
    with pytest.raises(ValueError, match="flow cache"):
        run_sequence(files, dets, sched, carrier="raft",
                     flow=np.zeros((9, 2, 32, 48), np.float16), carrier_cfg=_cfg())
    assert calls == []
    with pytest.raises(ValueError):
        run_sequence(files, dets, sched, carrier="raft", flow=None, carrier_cfg=_cfg())


def test_raft_carrier_moves_boxes_by_cached_flow(make_dataset, tmp_path):
    names = make_dataset(tmp_path, n_seq=1, n_frames=12)
    files = sorted((tmp_path / names[0] / "img1").glob("*.jpg"))
    dets = dict(np.load(tmp_path / f"{names[0]}.npz"))
    fl = np.zeros((11, 2, 32, 48), np.float16)
    fl[:, 0] = 1.0                                   # 1 px at scale 0.5 = 2 px per frame
    rows, n_calls = run_sequence(files, dets, stride_schedule(100), carrier="raft",
                                 flow=fl, carrier_cfg=_cfg())
    assert n_calls == 1
    r = {(t, i): x for t, i, x, *_ in rows}
    ids = sorted({i for _, i in r})
    assert r[(5, ids[0])] - r[(1, ids[0])] == pytest.approx(8.0, abs=1e-3)
    assert all(abs(c - 1.0) < 1e-9 for *_, c in rows)


def test_raft_does_not_read_gray_frames(make_dataset, tmp_path, monkeypatch):
    import sdb.track as tr
    names = make_dataset(tmp_path, n_seq=1, n_frames=6)
    files = sorted((tmp_path / names[0] / "img1").glob("*.jpg"))
    dets = dict(np.load(tmp_path / f"{names[0]}.npz"))
    monkeypatch.setattr(tr, "load_gray_sized", lambda *a, **k: (_ for _ in ()).throw(AssertionError("LK path")))
    monkeypatch.setattr(tr, "flow_box", lambda *a, **k: (_ for _ in ()).throw(AssertionError("LK path")))
    run_sequence(files, dets, stride_schedule(3), carrier="raft",
                 flow=np.zeros((5, 2, 32, 48), np.float16), carrier_cfg=_cfg())
