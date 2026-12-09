import hashlib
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


# ---- D9: light carrier ----
from sdb.track import LIGHT_KEYS, parse_light_config, snap_boxes  # noqa: E402


def _lcfg(**kw):
    c = dict(carrier="light", light_model="mobilenet_v3_large_fpn", light_score=0.5,
             snap_iou=0.5, snap="replace")
    c.update(kw)
    return c


def _write_lcfg(tmp_path, **kw):
    p = tmp_path / "l.json"
    p.write_text(json.dumps(_lcfg(**kw)))
    return p


def test_light_config_parses(tmp_path):
    cfg, sha = parse_light_config(_write_lcfg(tmp_path))
    assert cfg == _lcfg() and set(cfg) == set(LIGHT_KEYS)
    assert sha == hashlib.sha256((tmp_path / "l.json").read_bytes()).hexdigest()


@pytest.mark.parametrize("bad", [dict(carrier="raft"), dict(light_score=1.5), dict(light_score=-0.1),
                                 dict(snap_iou=0.0), dict(snap_iou=1.1), dict(snap="mean"),
                                 dict(light_model=3), dict(light_score=True), dict(extra=1)])
def test_light_config_rejects(tmp_path, bad):
    with pytest.raises(ValueError):
        parse_light_config(_write_lcfg(tmp_path, **bad))


def test_light_config_missing_key_rejected(tmp_path):
    p = tmp_path / "l.json"
    c = _lcfg()
    del c["snap"]
    p.write_text(json.dumps(c))
    with pytest.raises(ValueError):
        parse_light_config(p)


def _bx(*rows):
    return np.array(rows, np.float32).reshape(-1, 4)


def test_snap_no_light_boxes_unchanged():
    t = _bx([0, 0, 10, 20], [30, 0, 40, 20])
    for mode in ("replace", "blend"):
        assert np.array_equal(snap_boxes(t, _bx(), 0.5, mode), t)
    assert snap_boxes(_bx(), _bx([0, 0, 1, 1]), 0.5, "replace").shape == (0, 4)


def test_snap_below_iou_unchanged():
    t = _bx([0, 0, 10, 20])
    l = _bx([6, 0, 16, 20])                 # IoU 0.25
    assert np.array_equal(snap_boxes(t, l, 0.5, "replace"), t)


def test_snap_replace_and_blend():
    t = _bx([0, 0, 10, 20], [100, 0, 110, 20])
    l = _bx([1, 0, 11, 20])                 # IoU 9/11 with track 0 only
    r = snap_boxes(t, l, 0.5, "replace")
    assert np.array_equal(r[0], l[0]) and np.array_equal(r[1], t[1])
    b = snap_boxes(t, l, 0.5, "blend")
    assert np.allclose(b[0], [0.5, 0, 10.5, 20]) and np.array_equal(b[1], t[1])
    assert np.array_equal(t, _bx([0, 0, 10, 20], [100, 0, 110, 20]))   # input not modified


def test_snap_light_box_overlapping_two_tracks_goes_to_one_only():
    t = _bx([0, 0, 10, 20], [4, 0, 14, 20])
    l = _bx([2, 0, 12, 20])                 # IoU 2/3 with both
    r = snap_boxes(t, l, 0.5, "replace")
    snapped = [bool(np.array_equal(r[i], l[0])) for i in range(2)]
    assert sum(snapped) == 1
    assert np.array_equal(r[snapped.index(False)], t[snapped.index(False)])


def _light_setup(make_dataset, tmp_path, n_frames=12):
    names = make_dataset(tmp_path, n_seq=1, n_frames=n_frames)
    files = sorted((tmp_path / names[0] / "img1").glob("*.jpg"))
    dets = dict(np.load(tmp_path / f"{names[0]}.npz"))
    return files, dets


def _light_dets(dets, shift=0.0, n_frames=12, extra=None):
    """A light cache: the expensive boxes shifted by `shift` px, plus optional (frame, box, score)."""
    b, s, f = dets["boxes"].copy(), dets["scores"].copy(), dets["frame"].copy()
    b[:, [0, 2]] += shift
    if extra:
        b = np.concatenate([b, np.array([e[1] for e in extra], np.float32)])
        s = np.concatenate([s, np.array([e[2] for e in extra], np.float32)])
        f = np.concatenate([f, np.array([e[0] for e in extra], np.int32)])
    return dict(boxes=b, scores=s, frame=f, n_frames=np.int32(n_frames))


def test_light_wrong_frame_count_raises_before_tracking(make_dataset, tmp_path):
    files, dets = _light_setup(make_dataset, tmp_path)
    calls = []
    sched = lambda st: calls.append(st.frame) or False  # noqa: E731
    with pytest.raises(ValueError, match="light"):
        run_sequence(files, dets, sched, carrier="light", light_dets=_light_dets(dets, n_frames=11),
                     carrier_cfg=_lcfg())
    assert calls == []
    for kw in (dict(light_dets=None, carrier_cfg=_lcfg()), dict(light_dets=_light_dets(dets), carrier_cfg=None)):
        with pytest.raises(ValueError):
            run_sequence(files, dets, sched, carrier="light", **kw)


def test_light_no_effect_at_call_frames(make_dataset, tmp_path):
    files, dets = _light_setup(make_dataset, tmp_path)
    # light boxes exist only on call frames 1, 5, 9 (stride 4), shifted far from the call's boxes
    only_calls = {k: v for k, v in _light_dets(dets, shift=3.0).items()}
    m = np.isin(only_calls["frame"], [1, 5, 9])
    only_calls.update(boxes=only_calls["boxes"][m], scores=only_calls["scores"][m],
                      frame=only_calls["frame"][m])
    none = _light_dets(dets)
    none.update(boxes=none["boxes"][:0], scores=none["scores"][:0], frame=none["frame"][:0])
    a = run_sequence(files, dets, stride_schedule(4), carrier="light", light_dets=only_calls, carrier_cfg=_lcfg())
    b = run_sequence(files, dets, stride_schedule(4), carrier="light", light_dets=none, carrier_cfg=_lcfg())
    c = run_sequence(files, dets, stride_schedule(4))
    assert a == b == c


def test_light_snaps_between_calls_and_not_at_frame_one(make_dataset, tmp_path):
    files, dets = _light_setup(make_dataset, tmp_path)
    ld = _light_dets(dets, shift=2.0)
    rows, _ = run_sequence(files, dets, stride_schedule(100), carrier="light", light_dets=ld, carrier_cfg=_lcfg())
    lk, _ = run_sequence(files, dets, stride_schedule(100))
    r = {(t, i): (x, y, w, h) for t, i, x, y, w, h, c in rows}
    k = {(t, i): (x, y, w, h) for t, i, x, y, w, h, c in lk}
    ids = sorted({i for _, i in r})
    assert r[(1, ids[0])] == k[(1, ids[0])]            # frame 1: no light step
    # frame 3: replaced by the light box (x1 shifted by 2 from the expensive box of frame 3)
    sel = (ld["frame"] == 3)
    lx = sorted(ld["boxes"][sel][:, 0])
    got = sorted(r[(3, i)][0] for i in ids)
    assert np.allclose(got, lx, atol=0.01)


def test_light_boxes_never_create_tracks_or_low_score_snaps(make_dataset, tmp_path):
    files, dets = _light_setup(make_dataset, tmp_path)
    base = run_sequence(files, dets, stride_schedule(100))[0]
    # (a) only far-away light boxes, score 0.99: no track is near them, so nothing changes
    far = [(t, [80, 40, 90, 60], 0.99) for t in range(2, 13)]
    ld = _light_dets(dets, extra=far)
    empty = np.zeros(len(ld["frame"]), bool)
    empty[-len(far):] = True
    ld = dict(boxes=ld["boxes"][empty], scores=ld["scores"][empty], frame=ld["frame"][empty],
              n_frames=ld["n_frames"])
    rows, _ = run_sequence(files, dets, stride_schedule(100), carrier="light", light_dets=ld,
                           carrier_cfg=_lcfg())
    assert rows == base                      # no extra row, no changed box
    # (b) light boxes on the tracks but below light_score: nothing changes
    low = _light_dets(dets, shift=2.0)
    low["scores"] = np.full_like(low["scores"], 0.4)
    rows, _ = run_sequence(files, dets, stride_schedule(100), carrier="light", light_dets=low,
                           carrier_cfg=_lcfg())
    assert rows == base


def _spy(seen, real, t, l, i, m):
    out = real(t, l, i, m)
    seen.append((np.array(t), out))
    return out


def test_light_snaps_unconfirmed_tracks_too(make_dataset, tmp_path, monkeypatch):
    # a track with misses > 0 is matched like any other; reporting is unchanged (not reported)
    files, dets = _light_setup(make_dataset, tmp_path, n_frames=12)
    m = dets["frame"] != 5                       # at call 5 the detector sees nothing: all tracks miss
    d2 = dict(dets, boxes=dets["boxes"][m], scores=dets["scores"][m], frame=dets["frame"][m])
    ld = _light_dets(dets, shift=1.0)
    rows, _ = run_sequence(files, d2, stride_schedule(4), carrier="light", light_dets=ld, carrier_cfg=_lcfg())
    base, _ = run_sequence(files, d2, stride_schedule(4))
    # the snap step sees all 3 tracks at frames 6, 7, 8 although they have misses > 0, and
    # replaces their boxes by the light boxes (spy on the real snap_boxes)
    import sdb.track as tr
    seen = []
    real = tr.snap_boxes
    monkeypatch.setattr(tr, "snap_boxes", lambda t, l, i, m, **k: _spy(seen, real, t, l, i, m))
    run_sequence(files, d2, stride_schedule(4), carrier="light", light_dets=ld, carrier_cfg=_lcfg())
    assert [len(t) for t, _ in seen] == [3] * 9          # frames 2-4, 6-8, 10-12
    for (t, out), f in zip(seen[3:], (6, 7, 8)):
        lb = ld["boxes"][ld["frame"] == f]
        assert np.array_equal(out[np.argsort(out[:, 0])], lb[np.argsort(lb[:, 0])])
    assert not [r for r in rows if r[0] in (5, 6, 7, 8)]    # unconfirmed: not reported until a call matches
    assert {(t, i) for t, i, *_ in rows} == {(t, i) for t, i, *_ in base}


def test_lk_golden_unchanged_by_light_carrier(make_dataset, tmp_path):
    # hash taken from the code before the light carrier was added (D9 Task 1)
    files, dets = _light_setup(make_dataset, tmp_path)
    rows, n_calls = run_sequence(files, dets, stride_schedule(4))
    assert n_calls == 3 and len(rows) == 36
    assert hashlib.sha256(repr(rows).encode()).hexdigest() == \
        "f6756e84cdad214ea0e1473a292f947bc1317704bf41a3a0a96cfcb9ce8a3b3a"


# ---- D10: ambiguity veto (amb_iou) ----
def _naive_d9_snap(track_boxes, light_boxes, snap_iou, snap):
    """The D9 snap_boxes, verbatim (frozen copy for the byte-identity test)."""
    from sdb.track import match
    out = np.array(track_boxes, np.float32).reshape(-1, 4)
    if len(out) == 0 or len(light_boxes) == 0:
        return out
    pairs, _, _ = match(out, np.asarray(light_boxes, np.float32), snap_iou)
    for i, j in pairs:
        out[i] = light_boxes[j] if snap == "replace" else (out[i] + light_boxes[j]) / 2
    return out


def _rand_boxes(rng, n):
    xy = rng.uniform(0, 60, (n, 2))
    wh = rng.uniform(15, 40, (n, 2))
    return np.concatenate([xy, xy + wh], axis=1).astype(np.float32)


def test_snap_amb_none_equals_d9_on_random_inputs():
    rng = np.random.default_rng(7)
    for _ in range(200):
        t = _rand_boxes(rng, rng.integers(0, 7))
        l = _rand_boxes(rng, rng.integers(0, 7))
        for mode in ("replace", "blend"):
            for thr in (0.3, 0.5):
                a = snap_boxes(t, l, thr, mode)
                assert a.dtype == np.float32
                assert np.array_equal(a, _naive_d9_snap(t, l, thr, mode))
                assert np.array_equal(snap_boxes(t, l, thr, mode, amb_iou=None), a)


def test_snap_amb_veto_two_tracks_one_light_box_neither_snapped():
    t = _bx([0, 0, 10, 20], [4, 0, 14, 20])
    l = _bx([2, 0, 12, 20])                  # IoU 2/3 with both tracks
    for mode in ("replace", "blend"):
        assert np.array_equal(snap_boxes(t, l, 0.5, mode, amb_iou=0.3), t)
    assert not np.array_equal(snap_boxes(t, l, 0.5, "replace"), t)     # D9 would snap one


def test_snap_amb_veto_one_track_two_light_boxes_not_snapped():
    t = _bx([0, 0, 10, 20])
    l = _bx([1, 0, 11, 20], [3, 0, 13, 20])  # IoU 9/11 and 7/13 with the track
    assert np.array_equal(snap_boxes(t, l, 0.5, "replace", amb_iou=0.3), t)
    assert not np.array_equal(snap_boxes(t, l, 0.5, "replace"), t)


def test_snap_amb_unambiguous_pair_snaps_and_threshold_is_inclusive():
    t = _bx([0, 0, 10, 20], [100, 0, 110, 20])
    l = _bx([1, 0, 11, 20], [300, 0, 310, 20])
    r = snap_boxes(t, l, 0.5, "replace", amb_iou=0.3)
    assert np.array_equal(r[0], l[0]) and np.array_equal(r[1], t[1])
    # threshold is inclusive: another track with IoU exactly 0.5 vetoes at amb_iou 0.5, not at 0.51
    t2 = _bx([0, 0, 10, 20], [0, 0, 4, 20])
    l2 = _bx([0, 0, 8, 20])                  # IoU 0.8 with t2[0], exactly 0.5 with t2[1]
    assert np.array_equal(snap_boxes(t2, l2, 0.5, "replace", amb_iou=0.5), t2)
    assert np.array_equal(snap_boxes(t2, l2, 0.5, "replace", amb_iou=0.51)[0], l2[0])


def test_snap_amb_ignores_overlap_below_amb_iou():
    t = _bx([0, 0, 10, 20], [8, 0, 18, 20])  # IoU(t1, l) = 0.18 < amb_iou 0.3
    l = _bx([1, 0, 11, 20])
    r = snap_boxes(t, l, 0.5, "replace", amb_iou=0.3)
    assert np.array_equal(r[0], l[0]) and np.array_equal(r[1], t[1])


def test_snap_amb_permuting_tracks_permutes_output():
    # chain: the veto uses pre-snap boxes, so the order of tracks does not matter
    rng = np.random.default_rng(3)
    n_vetoed = 0
    for _ in range(100):
        t = _rand_boxes(rng, 5)
        l = _rand_boxes(rng, 5)
        st1, st2 = {}, {}
        base = snap_boxes(t, l, 0.4, "replace", amb_iou=0.2, stats=st1)
        perm = rng.permutation(5)
        out = snap_boxes(t[perm], l, 0.4, "replace", amb_iou=0.2, stats=st2)
        assert np.array_equal(out, base[perm])
        assert st1 == st2
        n_vetoed += st1["vetoed"]
    assert n_vetoed > 0


def test_snap_stats_counts_pairs_and_vetoed():
    st = {}
    t = _bx([0, 0, 10, 20], [4, 0, 14, 20], [100, 0, 110, 20])
    l = _bx([2, 0, 12, 20], [101, 0, 111, 20])
    snap_boxes(t, l, 0.5, "replace", amb_iou=0.3, stats=st)
    assert st == {"pairs": 2, "vetoed": 1}
    snap_boxes(t, l, 0.5, "replace", amb_iou=0.3, stats=st)     # accumulates
    assert st == {"pairs": 4, "vetoed": 2}
    st = {}
    snap_boxes(t, l, 0.5, "replace", stats=st)                  # no veto without amb_iou
    assert st == {"pairs": 2, "vetoed": 0}
    st = {}
    snap_boxes(_bx(), l, 0.5, "replace", amb_iou=0.3, stats=st)
    assert st == {"pairs": 0, "vetoed": 0}


def test_light_config_amb_iou(tmp_path):
    cfg, sha = parse_light_config(_write_lcfg(tmp_path, amb_iou=0.3))
    assert cfg == _lcfg(amb_iou=0.3)
    cfg, _ = parse_light_config(_write_lcfg(tmp_path, amb_iou=1))
    assert cfg["amb_iou"] == 1
    cfg, _ = parse_light_config(_write_lcfg(tmp_path))          # D9 config still valid
    assert "amb_iou" not in cfg
    for f in (ROOT / "configs/d9_attempt01.json", ROOT / "configs/d10_d9ref.json"):
        assert "amb_iou" not in parse_light_config(f)[0]
    assert parse_light_config(ROOT / "configs/d10_attempt01.json")[0] == _lcfg(amb_iou=0.3)


@pytest.mark.parametrize("bad", [0, 0.0, -0.1, 1.1, True, "0.3", None])
def test_light_config_amb_iou_rejects(tmp_path, bad):
    with pytest.raises(ValueError):
        parse_light_config(_write_lcfg(tmp_path, amb_iou=bad))


def test_light_d9_output_unchanged_golden(make_dataset, tmp_path):
    # hash taken from the D9 code before amb_iou existed (D10 Task 1), light carrier, no amb_iou
    files, dets = _light_setup(make_dataset, tmp_path)
    ld = _light_dets(dets, shift=2.0)
    rows, n_calls = run_sequence(files, dets, stride_schedule(4), carrier="light", light_dets=ld,
                                 carrier_cfg=_lcfg())
    assert n_calls == 3
    assert hashlib.sha256(repr(rows).encode()).hexdigest() == "4ab0d8d4ce39e14a45696274ac91235b42880631afcf2da2e7cb0ac57ffcbdf5"


def test_light_amb_off_equals_d9_and_on_differs_and_timing(make_dataset, tmp_path):
    files, dets = _light_setup(make_dataset, tmp_path)
    ld = _light_dets(dets, shift=2.0)
    d9, _ = run_sequence(files, dets, stride_schedule(4), carrier="light", light_dets=ld, carrier_cfg=_lcfg())
    tm = {}
    off, _ = run_sequence(files, dets, stride_schedule(4), carrier="light", light_dets=ld,
                          carrier_cfg=_lcfg(), timing=tm)
    assert off == d9
    assert tm["snap_pairs"] > 0 and tm["snap_vetoed"] == 0
    # amb_iou = 1.0 vetoes a pair only if another box has IoU 1 with it: rows equal D9 here
    one, _ = run_sequence(files, dets, stride_schedule(4), carrier="light", light_dets=ld,
                          carrier_cfg=_lcfg(amb_iou=1.0))
    assert one == d9
    # a second light box on top of every light box makes every pair ambiguous: nothing is snapped
    dup = dict(boxes=np.concatenate([ld["boxes"], ld["boxes"]]),
               scores=np.concatenate([ld["scores"], ld["scores"]]),
               frame=np.concatenate([ld["frame"], ld["frame"]]), n_frames=ld["n_frames"])
    tm2 = {}
    rows, _ = run_sequence(files, dets, stride_schedule(4), carrier="light", light_dets=dup,
                           carrier_cfg=_lcfg(amb_iou=0.3), timing=tm2)
    lk, _ = run_sequence(files, dets, stride_schedule(4))
    assert rows == lk
    assert tm2["snap_pairs"] > 0 and tm2["snap_vetoed"] == tm2["snap_pairs"]


# ---- Goal 07 direction 2: snap_hook and snap_boxes detail ----
def _d10_hook_setup(make_dataset, tmp_path):
    files, dets = _light_setup(make_dataset, tmp_path)
    # a second light box beside track 2 on frames 3, 6, 7: the ambiguity veto fires there
    extra = [(t, [8 + 28 + 0.2 * t + 4.5, 10.6, 8 + 28 + 0.2 * t + 18.5, 40.6], 0.8) for t in (3, 6, 7)]
    return files, dets, _light_dets(dets, shift=2.0, extra=extra)


def test_snap_hook_none_is_d10_identical(make_dataset, tmp_path):
    # hash taken from the D10 code before snap_hook existed (Goal 07 dir 2 Task 1): light, amb_iou 0.3
    files, dets, ld = _d10_hook_setup(make_dataset, tmp_path)
    want = "19c93c850e50f21434dcc06e91e900ac155fec6444733c880748915412f14358"
    kw = dict(carrier="light", light_dets=ld, carrier_cfg=_lcfg(amb_iou=0.3))
    tm0, tm1, tm2 = {}, {}, {}
    a, na = run_sequence(files, dets, stride_schedule(4), timing=tm0, **kw)
    b, nb = run_sequence(files, dets, stride_schedule(4), timing=tm1, snap_hook=None, **kw)
    passthrough = lambda t, tids, rep, pre, la, ls, out, detail: out  # noqa: E731
    c, nc = run_sequence(files, dets, stride_schedule(4), timing=tm2, snap_hook=passthrough, **kw)
    for rows in (a, b, c):
        assert hashlib.sha256(repr(rows).encode()).hexdigest() == want
    assert na == nb == nc == 3
    assert tm0["snap_vetoed"] == 3
    for k in ("snap_pairs", "snap_vetoed"):
        assert tm0[k] == tm1[k] == tm2[k]


def test_snap_hook_called_on_frames_without_light_boxes(make_dataset, tmp_path):
    files, dets = _light_setup(make_dataset, tmp_path)
    ld = _light_dets(dets, shift=2.0, extra=[(3, [80, 40, 90, 60], 0.1)])
    m = np.isin(ld["frame"], [3, 7])            # light boxes only on frames 3 and 7
    ld.update(boxes=ld["boxes"][m], scores=ld["scores"][m], frame=ld["frame"][m])
    seen = {}

    def hook(t, tids, rep, pre, la, ls, out, detail):
        seen[t] = (list(tids), list(rep), pre.copy(), la.copy(), ls.copy(), out.copy(),
                   {k: list(v) for k, v in detail.items()})
        res = out.copy()
        if t == 2:
            res[:, [0, 2]] += 5.0
        return res

    rows, _ = run_sequence(files, dets, stride_schedule(4), carrier="light", light_dets=ld,
                           carrier_cfg=_lcfg(amb_iou=0.3), snap_hook=hook)
    assert sorted(seen) == [2, 3, 4, 6, 7, 8, 10, 11, 12]          # every non-call frame t >= 2
    for t, (tids, rep, pre, la, ls, out, detail) in seen.items():
        assert len(tids) == len(rep) == len(pre) == len(out) == 3
        if t in (3, 7):
            sel = ld["frame"] == t
            assert np.array_equal(la, ld["boxes"][sel]) and np.array_equal(ls, ld["scores"][sel])
            assert list(detail["light_idx"]) == list(np.flatnonzero(ld["scores"][sel] >= 0.5))
            assert len(detail["snapped"]) == 3
        else:
            assert la.shape == (0, 4) and ls.shape == (0,)
            assert np.array_equal(out, pre)
            assert detail["pairs"] == detail["vetoed"] == detail["snapped"] == []
    assert len(seen[3][3]) == 4 and list(seen[3][6]["light_idx"]) == [0, 1, 2]   # unfiltered
    # the returned boxes replace the track boxes
    tids, _, pre2, *_ = seen[2]
    r2 = {i: (x, w) for t, i, x, y, w, h, c in rows if t == 2}
    for k, tid in enumerate(tids):
        assert np.isclose(r2[tid][0], pre2[k, 0] + 5.0, atol=1e-4)
        assert np.isclose(r2[tid][1], pre2[k, 2] - pre2[k, 0], atol=1e-4)


def test_snap_hook_needs_light_carrier(make_dataset, tmp_path):
    files, dets = _light_setup(make_dataset, tmp_path)
    with pytest.raises(ValueError, match="snap_hook"):
        run_sequence(files, dets, stride_schedule(4), snap_hook=lambda *a: a[6])


def test_snap_detail_lists():
    t = _bx([0, 0, 10, 20], [4, 0, 14, 20], [100, 0, 110, 20])
    l = _bx([2, 0, 12, 20], [101, 0, 111, 20])
    d = {}
    r = snap_boxes(t, l, 0.5, "replace", amb_iou=0.3, detail=d)
    assert len(d["pairs"]) == 2 and d["snapped"] == [(2, 1)] and len(d["vetoed"]) == 1
    assert d["vetoed"][0][1] == 0
    assert np.array_equal(r, snap_boxes(t, l, 0.5, "replace", amb_iou=0.3))
    d = {}
    snap_boxes(_bx(), l, 0.5, "replace", amb_iou=0.3, detail=d)
    assert d == {"pairs": [], "vetoed": [], "snapped": []}
    rng = np.random.default_rng(11)
    n_v = n_s = 0
    for _ in range(200):
        t = _rand_boxes(rng, rng.integers(0, 7))
        l = _rand_boxes(rng, rng.integers(0, 7))
        for amb in (None, 0.2):
            d, st = {}, {}
            r = snap_boxes(t, l, 0.4, "replace", amb_iou=amb, stats=st, detail=d)
            assert np.array_equal(r, snap_boxes(t, l, 0.4, "replace", amb_iou=amb))
            p, v, s = set(d["pairs"]), set(d["vetoed"]), set(d["snapped"])
            assert v | s <= p and not v & s and v | s == p
            assert len(p) == len(d["pairs"]) == st["pairs"] and len(v) == st["vetoed"]
            assert all(isinstance(x, int) for pr in d["pairs"] for x in pr)
            for i, j in s:
                assert np.array_equal(r[i], l[j])
            if amb is None:
                assert not v
            n_v += len(v)
            n_s += len(s)
    assert n_v > 0 and n_s > 0


# ---- D11: consistency check (consist_scale) and re-acquisition (reacq_iou) ----
from sdb.track import consistent, parse_light_config, reacquire_step, snap_boxes  # noqa: E402


def _reacq(pre, light, snap_iou=0.5, amb_iou=None, consist_scale=None, reacq_iou=None):
    """D10 snap then reacquire_step, as run_sequence does it; returns (out, d10_out, stats, detail)."""
    pre = np.asarray(pre, np.float32).reshape(-1, 4)
    light = np.asarray(light, np.float32).reshape(-1, 4)
    d, st = {}, {}
    d10 = snap_boxes(pre, light, snap_iou, "replace", amb_iou=amb_iou, detail=d)
    out = reacquire_step(pre, d10.copy(), light, d, consist_scale, reacq_iou, stats=st)
    return out, d10, st, d


def test_light_config_d11_keys(tmp_path):
    cfg, _ = parse_light_config(_write_lcfg(tmp_path, amb_iou=0.3, consist_scale=1.3, reacq_iou=0.1))
    assert cfg == _lcfg(amb_iou=0.3, consist_scale=1.3, reacq_iou=0.1)
    cfg, _ = parse_light_config(_write_lcfg(tmp_path, consist_scale=2))
    assert cfg["consist_scale"] == 2 and "reacq_iou" not in cfg
    cfg, _ = parse_light_config(_write_lcfg(tmp_path, reacq_iou=0.49))
    assert cfg["reacq_iou"] == 0.49 and "consist_scale" not in cfg
    # D10 and D9 configs still valid and carry no D11 key
    assert parse_light_config(ROOT / "configs/d10_attempt01.json")[0] == _lcfg(amb_iou=0.3)
    assert parse_light_config(ROOT / "configs/d9_attempt01.json")[0] == _lcfg()
    assert parse_light_config(ROOT / "configs/d11_attempt01.json")[0] == \
        _lcfg(amb_iou=0.3, consist_scale=1.3, reacq_iou=0.1)


@pytest.mark.parametrize("bad", [dict(consist_scale=1), dict(consist_scale=1.0), dict(consist_scale=0.9),
                                 dict(consist_scale=-2), dict(consist_scale=True),
                                 dict(consist_scale="1.3"), dict(consist_scale=None),
                                 dict(reacq_iou=0.5), dict(reacq_iou=0.6), dict(reacq_iou=0),
                                 dict(reacq_iou=-0.1), dict(reacq_iou=True), dict(reacq_iou="0.1"),
                                 dict(reacq_iou=None), dict(reacq_iou=0.3, snap_iou=0.3)])
def test_light_config_d11_rejects(tmp_path, bad):
    with pytest.raises(ValueError):
        parse_light_config(_write_lcfg(tmp_path, **bad))


def test_consistent_formula_bounds_inclusive():
    p = np.array([0, 0, 10, 10], np.float32)
    ok = lambda b, s: consistent(np.array(b, np.float32), p, s)  # noqa: E731
    assert ok([0, 0, 20, 20], 2.0) and ok([0, 0, 5, 5], 2.0)          # area ratio 4 and 1/4
    assert not ok([0, 0, 20, 21], 2.0) and not ok([0, 0, 5, 4.9], 2.0)
    assert ok([0, 0, 20, 10], 2.0) and ok([0, 0, 10, 20], 2.0)        # aspect ratio 2 and 1/2
    assert not ok([0, 0, 21, 10], 2.0) and not ok([0, 0, 10, 21], 2.0)
    assert not ok([0, 0, 12, 10], 1.1) and ok([0, 0, 10.5, 10], 1.1)
    assert not ok([0, 0, 0, 10], 2.0) and not consistent(p, np.array([5, 5, 5, 9], np.float32), 2.0)


def test_reacquire_both_none_returns_out_unchanged():
    rng = np.random.default_rng(5)
    for _ in range(50):
        pre, light = _rand_boxes(rng, 4), _rand_boxes(rng, 4)
        d = {}
        out = snap_boxes(pre, light, 0.4, "replace", amb_iou=0.2, detail=d)
        st = {}
        got = reacquire_step(pre, out, light, d, None, None, stats=st)
        assert got is out or np.array_equal(got, out)
        assert st == {"consist_rejected": 0, "reacq_snapped": 0}


def test_consist_rejected_snap_keeps_pre_box_and_is_not_reacquired():
    # track 0 pairs with A (IoU 0.556) but A's area is 1.8x track 0's: rejected at s = 1.3.
    # C beside track 0 (IoU 0.111, same size, unique) would be a re-acquisition candidate if track 0
    # were eligible; it is not (it has a Hungarian pair).
    pre = _bx([0, 0, 10, 20])
    A, C = [0, 0, 10, 36], [-8, 0, 2, 20]
    out, d10, st, d = _reacq(pre, _bx(A, C), consist_scale=1.3, reacq_iou=0.1)
    assert np.array_equal(d10[0], _bx(A)[0])            # D10 alone snaps it
    assert np.array_equal(out, pre)
    assert st == {"consist_rejected": 1, "reacq_snapped": 0}
    # consistency check only: the same rejection
    out2, _, st2, _ = _reacq(pre, _bx(A, C), consist_scale=1.3)
    assert np.array_equal(out2, pre) and st2 == {"consist_rejected": 1, "reacq_snapped": 0}
    # a consistent snap is kept
    out3, _, st3, _ = _reacq(pre, _bx([1, 0, 11, 20]), consist_scale=1.3, reacq_iou=0.1)
    assert np.array_equal(out3, _bx([1, 0, 11, 20])) and st3["consist_rejected"] == 0


def test_rejected_box_is_not_a_candidate_for_another_track():
    # track 0 pairs with A and is rejected; track 1 (no pair) overlaps A (IoU 0.17, consistent with
    # track 1) and B (IoU 0.333, unique). A is excluded as a Hungarian-paired box, so track 1 has
    # exactly one candidate, B, and is snapped to it.
    pre = _bx([0, 0, 10, 20], [7, 0, 17, 34])
    A, B = [0, 0, 10, 36], [12, 0, 22, 34]
    out, d10, st, d = _reacq(pre, _bx(A, B), consist_scale=1.3, reacq_iou=0.1)
    assert d["pairs"] == [(0, 0)]
    assert np.array_equal(out[0], pre[0]) and np.array_equal(out[1], _bx(B)[0])
    assert st == {"consist_rejected": 1, "reacq_snapped": 1}


def test_reacquire_single_unique_candidate_snaps_threshold_inclusive():
    pre = _bx([0, 0, 10, 20], [100, 0, 110, 20])
    L = _bx([6, 0, 16, 20])                              # IoU 0.25 with track 0, 0 with track 1
    out, d10, st, _ = _reacq(pre, L, reacq_iou=0.1)
    assert np.array_equal(d10, pre)                      # below snap_iou: D10 does nothing
    assert np.array_equal(out[0], L[0]) and np.array_equal(out[1], pre[1])
    assert st == {"consist_rejected": 0, "reacq_snapped": 1}
    out, _, st, _ = _reacq(pre, L, reacq_iou=0.25)       # inclusive
    assert np.array_equal(out[0], L[0])
    out, _, st, _ = _reacq(pre, L, reacq_iou=0.26)
    assert np.array_equal(out, pre) and st["reacq_snapped"] == 0
    out, _, st, _ = _reacq(pre, L, consist_scale=1.3)    # no reacq_iou: no re-acquisition
    assert np.array_equal(out, pre) and st["reacq_snapped"] == 0


def test_reacquire_two_tracks_near_one_box_neither_snapped():
    pre = _bx([0, 0, 10, 20], [14, 0, 24, 20])
    L = _bx([7, 0, 17, 20])                              # IoU 0.176 with both
    out, _, st, _ = _reacq(pre, L, consist_scale=1.3, reacq_iou=0.1)
    assert np.array_equal(out, pre) and st["reacq_snapped"] == 0
    out, _, _, _ = _reacq(pre[:1], L, consist_scale=1.3, reacq_iou=0.1)   # alone it would snap
    assert np.array_equal(out[0], L[0])


def test_reacquire_box_overlapping_a_paired_track_is_not_unique():
    # the box overlaps track 1 (which is D10-snapped elsewhere) at >= reacq_iou: no snap of track 0
    pre = _bx([0, 0, 10, 20], [14, 0, 24, 20])
    L = _bx([7, 0, 17, 20], [15, 0, 25, 20])             # box 1 snaps track 1 (IoU 0.818)
    out, _, st, d = _reacq(pre, L, consist_scale=1.3, reacq_iou=0.1)
    assert d["snapped"] == [(1, 1)]
    assert np.array_equal(out[0], pre[0]) and np.array_equal(out[1], L[1])
    assert st["reacq_snapped"] == 0


def test_reacquire_one_track_near_two_boxes_not_snapped():
    pre = _bx([0, 0, 10, 20])
    L = _bx([6, 0, 16, 20], [-6, 0, 4, 20])              # IoU 0.25 each
    out, _, st, _ = _reacq(pre, L, consist_scale=1.3, reacq_iou=0.1)
    assert np.array_equal(out, pre) and st["reacq_snapped"] == 0
    out, _, _, _ = _reacq(pre, L[:1], consist_scale=1.3, reacq_iou=0.1)
    assert np.array_equal(out[0], L[0])


def test_reacquire_inconsistent_box_is_not_a_candidate():
    pre = _bx([0, 0, 10, 20])
    good, big = [6, 0, 16, 20], [-12, 0, 4, 40]          # big: IoU 0.125, area 3.2x
    out, _, st, _ = _reacq(pre, _bx(good, big), consist_scale=1.3, reacq_iou=0.1)
    assert np.array_equal(out[0], _bx(good)[0]) and st["reacq_snapped"] == 1
    out, _, st, _ = _reacq(pre, _bx(big), consist_scale=1.3, reacq_iou=0.1)
    assert np.array_equal(out, pre) and st["reacq_snapped"] == 0
    # without consist_scale the big box is a candidate: two candidates, no snap
    out, _, st, _ = _reacq(pre, _bx(good, big), reacq_iou=0.1)
    assert np.array_equal(out, pre) and st["reacq_snapped"] == 0


def test_reacquire_vetoed_track_is_not_eligible():
    # D10 pair (track 0, box 0) vetoed by amb_iou (track 1 overlaps box 0); track 0 has a pair, so
    # it may not re-acquire box 0 or anything else
    pre = _bx([0, 0, 10, 20], [4, 0, 14, 20])
    L = _bx([2, 0, 12, 20])
    out, _, st, d = _reacq(pre, L, amb_iou=0.3, consist_scale=1.3, reacq_iou=0.1)
    assert len(d["vetoed"]) == 1 and np.array_equal(out, pre) and st["reacq_snapped"] == 0


def test_reacquire_permuting_tracks_permutes_output():
    rng = np.random.default_rng(13)
    n_rej = n_re = 0
    for _ in range(300):
        n = int(rng.integers(1, 7))
        pre = _rand_boxes(rng, n)
        L = _rand_boxes(rng, int(rng.integers(0, 7)))
        base, _, st1, _ = _reacq(pre, L, snap_iou=0.5, amb_iou=0.3, consist_scale=1.3, reacq_iou=0.1)
        perm = rng.permutation(n)
        out, _, st2, _ = _reacq(pre[perm], L, snap_iou=0.5, amb_iou=0.3, consist_scale=1.3,
                                reacq_iou=0.1)
        assert np.array_equal(out, base[perm]) and st1 == st2
        assert out.dtype == np.float32
        n_rej += st1["consist_rejected"]
        n_re += st1["reacq_snapped"]
    assert n_rej > 0 and n_re > 0


def test_light_d11_keys_absent_or_inert_equal_d10(make_dataset, tmp_path):
    files, dets, ld = _d10_hook_setup(make_dataset, tmp_path)
    want = "19c93c850e50f21434dcc06e91e900ac155fec6444733c880748915412f14358"   # D10 golden
    tm = {}
    rows, _ = run_sequence(files, dets, stride_schedule(4), carrier="light", light_dets=ld,
                           carrier_cfg=_lcfg(amb_iou=0.3, consist_scale=1e6), timing=tm)
    assert hashlib.sha256(repr(rows).encode()).hexdigest() == want
    assert tm["consist_rejected"] == 0 and tm["reacq_snapped"] == 0
    tm = {}
    run_sequence(files, dets, stride_schedule(4), carrier="light", light_dets=ld,
                 carrier_cfg=_lcfg(amb_iou=0.3), timing=tm)
    assert tm["consist_rejected"] == 0 and tm["reacq_snapped"] == 0


def test_light_consist_rejects_every_snap_of_scaled_boxes(make_dataset, tmp_path):
    files, dets = _light_setup(make_dataset, tmp_path)
    ld = _light_dets(dets, shift=0.0)
    ld["boxes"][:, 3] += 6.0                     # 30 -> 36 px tall: area 1.2x, aspect 0.83x
    tm = {}
    rows, _ = run_sequence(files, dets, stride_schedule(4), carrier="light", light_dets=ld,
                           carrier_cfg=_lcfg(consist_scale=1.1), timing=tm)
    lk, _ = run_sequence(files, dets, stride_schedule(4))
    assert rows == lk
    assert tm["snap_pairs"] > 0 and tm["consist_rejected"] == tm["snap_pairs"]
    d10, _ = run_sequence(files, dets, stride_schedule(4), carrier="light", light_dets=ld,
                          carrier_cfg=_lcfg(consist_scale=1.3))
    assert d10 == run_sequence(files, dets, stride_schedule(4), carrier="light", light_dets=ld,
                               carrier_cfg=_lcfg())[0] != lk


def test_light_reacquires_below_snap_iou_and_hook_sees_result(make_dataset, tmp_path):
    files, dets = _light_setup(make_dataset, tmp_path)
    ld = _light_dets(dets, shift=6.0)            # IoU about 0.4 < snap_iou: D10 never snaps
    low = _light_dets(dets, shift=6.0)
    low["scores"][:] = 0.4                       # below light_score: never a candidate
    lk, _ = run_sequence(files, dets, stride_schedule(4))
    d10, _ = run_sequence(files, dets, stride_schedule(4), carrier="light", light_dets=ld,
                          carrier_cfg=_lcfg(amb_iou=0.3))
    assert d10 == lk
    tm = {}
    kw = dict(carrier="light", light_dets=ld, carrier_cfg=_lcfg(amb_iou=0.3, consist_scale=1.3,
                                                                  reacq_iou=0.1))
    rows, _ = run_sequence(files, dets, stride_schedule(4), timing=tm, **kw)
    assert rows != lk and tm["reacq_snapped"] > 0
    seen = {}

    def hook(t, tids, rep, pre, la, ls, out, detail):
        seen[t] = out.copy()
        return out

    assert run_sequence(files, dets, stride_schedule(4), snap_hook=hook, **kw)[0] == rows
    moved = [t for t in seen if t in (2, 3, 4) and np.allclose(seen[t][:, 0], [8 + 0.5 + 0.2 * t + 6 + 28 * k
                                                                             for k in range(3)], atol=1e-4)]
    assert moved == [2, 3, 4]                     # the hook gets the re-acquired boxes
    tm2 = {}
    assert run_sequence(files, dets, stride_schedule(4), carrier="light", light_dets=low, timing=tm2,
                        carrier_cfg=_lcfg(amb_iou=0.3, consist_scale=1.3, reacq_iou=0.1))[0] == lk
    assert tm2.get("reacq_snapped", 0) == 0


# ---- D12: carrier "lkv" ----
from sdb.track import LKV_KEYS, Track, parse_lkv_config, velocity_step  # noqa: E402


def _lkv_cfg(**kw):
    return {"carrier": "lkv", "vel_conf": 0.75, "vel_weight": 0.5, **kw}


def _write_lkv(tmp_path, cfg=None, **kw):
    p = tmp_path / "lkv.json"
    p.write_text(json.dumps(cfg if cfg is not None else _lkv_cfg(**kw)))
    return p


def test_lkv_config_parses(tmp_path):
    cfg, sha = parse_lkv_config(_write_lkv(tmp_path))
    assert cfg == _lkv_cfg()
    assert sha == hashlib.sha256((tmp_path / "lkv.json").read_bytes()).hexdigest()
    assert parse_lkv_config(ROOT / "configs/d12_attempt01.json")[0] == _lkv_cfg()
    assert parse_lkv_config(_write_lkv(tmp_path, vel_conf=1, vel_weight=1))[0]["vel_conf"] == 1


@pytest.mark.parametrize("bad", [dict(vel_conf=0), dict(vel_weight=1.5), dict(vel_conf=1.5),
                                 dict(vel_weight=0), dict(vel_conf=True), dict(vel_weight="0.5"),
                                 dict(carrier="light"), dict(extra=1)])
def test_lkv_config_rejects(tmp_path, bad):
    with pytest.raises(ValueError):
        parse_lkv_config(_write_lkv(tmp_path, **bad))


def test_lkv_config_missing_key_rejected(tmp_path):
    cfg = _lkv_cfg()
    del cfg["vel_weight"]
    with pytest.raises(ValueError, match="keys"):
        parse_lkv_config(_write_lkv(tmp_path, cfg=cfg))
    assert set(LKV_KEYS) == {"carrier", "vel_conf", "vel_weight"}


OLD = np.array([10, 10, 30, 50], np.float32)      # centre (20, 30), 20 x 40
LKB = np.array([12, 11, 34, 51], np.float32)      # centre (23, 31), 22 x 40


def test_velocity_step_weight_one_moves_by_v_with_lk_size():
    box, blended = velocity_step(LKB, OLD, 0.5, np.array([4.0, -2.0]), 0.75, 1.0)
    assert blended
    assert np.allclose((box[:2] + box[2:]) / 2, [24.0, 28.0])
    assert np.allclose(box[2:] - box[:2], LKB[2:] - LKB[:2])


def test_velocity_step_blends_with_lk_displacement():
    box, blended = velocity_step(LKB, OLD, 0.0, np.array([4.0, -2.0]), 0.75, 0.5)
    assert blended
    # 20 + 0.5 * 4 + 0.5 * 3, 30 + 0.5 * -2 + 0.5 * 1
    assert np.allclose((box[:2] + box[2:]) / 2, [23.5, 29.5])


def test_velocity_step_conf_at_or_above_threshold_is_flow_box_exactly():
    for c in (0.75, 0.9, 1.0):
        box, blended = velocity_step(LKB, OLD, c, np.array([4.0, -2.0]), 0.75, 0.5)
        assert not blended and np.array_equal(box, LKB)


def test_velocity_step_without_velocity_is_lk_box_even_at_zero_conf():
    box, blended = velocity_step(LKB, OLD, 0.0, None, 0.75, 0.5)
    assert not blended and np.array_equal(box, LKB)


def test_track_velocity_from_last_two_matched_boxes():
    tr = Track(1, np.array([0, 0, 10, 10], np.float32))
    assert tr.velocity() is None
    tr.note_det(1, np.array([0, 0, 10, 10]))
    assert tr.velocity() is None                       # the birth box alone: no velocity
    tr.note_det(13, np.array([12, 24, 22, 34]))
    assert np.allclose(tr.velocity(), [1.0, 2.0])
    tr.note_det(37, np.array([36, 24, 46, 34]))        # call 25 was missed: nothing noted
    assert len(tr.det_hist) == 2 and [f for f, _ in tr.det_hist] == [13, 37]
    assert np.allclose(tr.velocity(), [1.0, 0.0])      # (c37 - c13) / 24


def _flow_stub(monkeypatch, conf=0.0):
    """flow_box that leaves the box where it is, with confidence conf."""
    monkeypatch.setattr("sdb.track.flow_box", lambda prev, cur, box, *a: (
        box.copy(), conf, np.zeros(64, np.float32)))


def _moving_dets(frames, vx=1.0, n=40):
    b = np.array([[10 + vx * (f - 1), 10, 30 + vx * (f - 1), 40] for f in frames], np.float32)
    return {"boxes": b, "scores": np.full(len(frames), 0.9, np.float32),
            "frame": np.array(frames, np.int32), "n_frames": np.int32(n)}


def test_lkv_missed_call_keeps_boxes_and_matched_call_shifts_them(make_dataset, tmp_path,
                                                                    monkeypatch):
    names = make_dataset(tmp_path, n_seq=1, n_frames=40)
    files = sorted((tmp_path / names[0] / "img1").glob("*.jpg"))
    _flow_stub(monkeypatch)
    import sdb.track as trk
    seen = {}                 # frame t -> velocity the step saw (velocity_step runs once per t >= 2)
    n = {"t": 1}

    def spy(lk, old, conf, vel, vc, vw):
        n["t"] += 1
        seen[n["t"]] = None if vel is None else vel.copy()
        return lk, False      # never move: the track stays where the detections are
    monkeypatch.setattr(trk, "velocity_step", spy)
    x1 = {1: 10.0, 13: 16.0, 37: 18.0}      # call 25 sees nothing
    dets = {"boxes": np.array([[x, 10, x + 20, 40] for x in x1.values()], np.float32),
            "scores": np.full(3, 0.9, np.float32), "frame": np.array(list(x1), np.int32),
            "n_frames": np.int32(40)}
    rows, _ = run_sequence(files, dets, stride_schedule(12), carrier="lkv",
                           carrier_cfg=_lkv_cfg())
    assert all(seen[t] is None for t in range(2, 14))            # frame 13: only the birth box
    for t in range(14, 38):                                      # boxes 1 and 13: 6 / 12
        assert np.allclose(seen[t], [0.5, 0.0]), t               # incl. frames 26..37 after miss
    for t in range(38, 41):                                      # boxes 13 and 37: 2 / 24
        assert np.allclose(seen[t], [2 / 24, 0.0]), t
    assert {r[1] for r in rows} == {1}                           # one track, never dropped


def test_lkv_new_track_with_failed_lk_stays_at_lk_box(make_dataset, tmp_path, monkeypatch):
    names = make_dataset(tmp_path, n_seq=1, n_frames=12)
    files = sorted((tmp_path / names[0] / "img1").glob("*.jpg"))
    _flow_stub(monkeypatch, conf=0.0)
    dets = _moving_dets([1], n=12)
    timing = {}
    rows, _ = run_sequence(files, dets, stride_schedule(12), carrier="lkv",
                           carrier_cfg=_lkv_cfg(vel_conf=1.0, vel_weight=1.0), timing=timing)
    assert {tuple(r[2:6]) for r in rows} == {(10.0, 10.0, 20.0, 30.0)}
    assert timing == {"flow_ms": timing["flow_ms"], "lk_steps": 11, "vel_steps": 0}


def test_lkv_blends_when_velocity_known_and_conf_low(make_dataset, tmp_path, monkeypatch):
    names = make_dataset(tmp_path, n_seq=1, n_frames=20)
    files = sorted((tmp_path / names[0] / "img1").glob("*.jpg"))
    _flow_stub(monkeypatch, conf=0.0)
    dets = _moving_dets([1, 13], vx=0.5, n=20)
    timing = {}
    rows, _ = run_sequence(files, dets, stride_schedule(12), carrier="lkv",
                           carrier_cfg=_lkv_cfg(vel_weight=1.0), timing=timing)
    x = {r[0]: r[2] for r in rows if r[1] == 1}
    assert x[12] == pytest.approx(10.0)                    # no velocity yet
    assert x[14] == pytest.approx(16.5)                    # det at 13 (x1 = 16), then + v = 0.5
    assert x[19] == pytest.approx(19.0)
    assert timing["vel_steps"] == 7 and timing["lk_steps"] == 19


def test_lkv_requires_cfg_and_unknown_carrier_still_rejected(make_dataset, tmp_path):
    names = make_dataset(tmp_path, n_seq=1, n_frames=12)
    files = sorted((tmp_path / names[0] / "img1").glob("*.jpg"))
    dets = dict(np.load(tmp_path / f"{names[0]}.npz"))
    with pytest.raises(ValueError):
        run_sequence(files, dets, stride_schedule(4), carrier="lkv")
    with pytest.raises(ValueError):
        run_sequence(files, dets, stride_schedule(4), carrier="nope")


def test_track_velocity_needs_boxes_at_least_12_frames_apart():
    tr = Track(1, np.array([0, 0, 10, 10], np.float32))
    tr.note_det(1, np.array([0, 0, 10, 10]))
    tr.note_det(12, np.array([11, 0, 21, 10]))         # Δf = 11
    assert tr.velocity() is None
    tr.det_hist = []
    tr.note_det(1, np.array([0, 0, 10, 10]))
    tr.note_det(13, np.array([12, 0, 22, 10]))         # Δf = 12
    assert np.allclose(tr.velocity(), [1.0, 0.0])


def test_lkv_phase3_velocity_only_after_second_12_frame_span(make_dataset, tmp_path, monkeypatch):
    names = make_dataset(tmp_path, n_seq=1, n_frames=30)
    files = sorted((tmp_path / names[0] / "img1").glob("*.jpg"))
    _flow_stub(monkeypatch)
    import sdb.track as trk
    seen, n = {}, {"t": 1}

    def spy(lk, old, conf, vel, vc, vw):
        n["t"] += 1
        seen[n["t"]] = None if vel is None else vel.copy()
        return lk, False
    monkeypatch.setattr(trk, "velocity_step", spy)
    x1 = {1: 10.0, 4: 11.0, 16: 17.0}                  # calls at 1, 4, 16, 28
    dets = {"boxes": np.array([[x, 10, x + 20, 40] for x in x1.values()], np.float32),
            "scores": np.full(3, 0.9, np.float32), "frame": np.array(list(x1), np.int32),
            "n_frames": np.int32(30)}
    run_sequence(files, dets, stride_schedule(12, 3), carrier="lkv", carrier_cfg=_lkv_cfg(vel_conf=1.0))
    assert all(seen[t] is None for t in range(2, 17))  # 1 and 4 are 3 apart; 4 and 16 only after 16
    for t in range(17, 31):                            # boxes 4 and 16: 6 / 12
        assert np.allclose(seen[t], [0.5, 0.0]), t


# ---- D13: carrier "lkb" (background-masked LK) ----
import cv2  # noqa: E402

from sdb.track import (FB_MAX, FLOW_SCALE, GRID, LKB_KEYS, MIN_POINTS, background_motion,  # noqa: E402
                       flow_box, masked_flow_box, parse_lkb_config)


def _lkb_cfg(**kw):
    return {"carrier": "lkb", "bg_tol": 1.0, "fg_min": 0.25, **kw}


def _write_lkb(tmp_path, cfg=None, **kw):
    p = tmp_path / "lkb.json"
    p.write_text(json.dumps(cfg if cfg is not None else _lkb_cfg(**kw)))
    return p


def test_lkb_config_parses(tmp_path):
    cfg, sha = parse_lkb_config(_write_lkb(tmp_path))
    assert cfg == _lkb_cfg()
    assert sha == hashlib.sha256((tmp_path / "lkb.json").read_bytes()).hexdigest()
    assert parse_lkb_config(ROOT / "configs/d13_attempt01.json")[0] == _lkb_cfg()
    assert parse_lkb_config(_write_lkb(tmp_path, bg_tol=2, fg_min=1))[0]["fg_min"] == 1
    assert set(LKB_KEYS) == {"carrier", "bg_tol", "fg_min"}


@pytest.mark.parametrize("bad", [dict(bg_tol=0), dict(bg_tol=-1.0), dict(bg_tol=float("inf")),
                                 dict(bg_tol=True), dict(bg_tol="1"), dict(fg_min=0),
                                 dict(fg_min=1.5), dict(fg_min=True), dict(fg_min="0.25"),
                                 dict(carrier="lkv"), dict(extra=1)])
def test_lkb_config_rejects(tmp_path, bad):
    with pytest.raises(ValueError):
        parse_lkb_config(_write_lkb(tmp_path, **bad))


def test_lkb_config_missing_key_rejected(tmp_path):
    cfg = _lkb_cfg()
    del cfg["fg_min"]
    with pytest.raises(ValueError, match="keys"):
        parse_lkb_config(_write_lkb(tmp_path, cfg=cfg))


def _texture(seed, h=120, w=160):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 1.5)
    img = (img - img.min()) / (img.max() - img.min())
    return (img * 255).astype(np.uint8)


# A box whose grid is exactly representable (flow-scale w = h = 35, grid step 4).
EXACT = np.array([20, 20, 90, 90], np.float32)


def _fake_lk(monkeypatch, disp):
    """calcOpticalFlowPyrLK stub: forward call moves point i by disp[i], backward undoes it."""
    calls = {"n": 0}

    def fake(prev, cur, p0, nxt, **kw):
        calls["n"] += 1
        n = len(p0)
        d = np.asarray(disp, np.float32).reshape(-1, 2)
        assert len(d) == n
        sign = 1 if calls["n"] % 2 == 1 else -1
        p1 = (p0.reshape(-1, 2) + sign * d).reshape(-1, 1, 2).astype(np.float32)
        return p1, np.ones((n, 1), np.uint8), np.zeros((n, 1), np.float32)
    monkeypatch.setattr("sdb.track.cv2.calcOpticalFlowPyrLK", fake)


def _disp(n_moved, d_moved, d_rest=(0.0, 0.0), n=GRID * GRID):
    out = np.tile(np.array(d_rest, np.float32), (n, 1))
    out[:n_moved] = d_moved
    return out


IMG = np.zeros((120, 160), np.uint8)


def test_masked_step_bg_none_equals_flow_box_exactly():
    prev, cur = _texture(1), np.roll(_texture(1), 2, axis=1)
    box = np.array([40, 30, 120, 150], np.float32)
    want = flow_box(prev, cur, box)
    got = masked_flow_box(prev, cur, box, None, 1.0, 0.25)
    assert got[3] is False and got[4] is False
    assert np.array_equal(got[0], want[0]) and got[1] == want[1] and np.array_equal(got[2], want[2])


def test_background_motion_none_when_boxes_cover_frame():
    prev, cur = _texture(1), np.roll(_texture(1), 2, axis=1)
    full = np.array([[0, 0, 320, 240]], np.float32)       # full-res frame is twice the flow frame
    assert background_motion(prev, cur, full) is None
    assert background_motion(prev, cur, np.zeros((0, 4), np.float32)) is not None


def test_background_motion_median_of_static_and_shifted_frames():
    prev = _texture(2)
    assert np.allclose(background_motion(prev, prev.copy(), np.array([[100, 80, 160, 200]],
                                                                    np.float32)), [0, 0], atol=0.05)
    cur = np.roll(prev, 3, axis=1)                        # camera pan: everything moves +3 px
    bg = background_motion(prev, cur, np.array([[100, 80, 160, 200]], np.float32))
    assert bg is not None and bg.shape == (2,) and np.allclose(bg, [3, 0], atol=0.3)


def test_background_motion_ignores_points_inside_boxes_inclusive(monkeypatch):
    seen = {}

    def fake(prev, cur, p0, nxt, **kw):
        seen.setdefault("p", p0.reshape(-1, 2).copy())
        n = len(p0)
        return p0.copy(), np.ones((n, 1), np.uint8), np.zeros((n, 1), np.float32)
    monkeypatch.setattr("sdb.track.cv2.calcOpticalFlowPyrLK", fake)
    bg = background_motion(IMG, IMG, np.zeros((0, 4), np.float32))
    p = seen["p"]
    assert p.shape == (24 * 14, 2) and np.allclose(bg, 0)
    assert p[:, 0].min() == pytest.approx(0.03 * 160, abs=1e-3)
    assert p[:, 0].max() == pytest.approx(0.97 * 160, abs=1e-3)
    assert p[:, 1].min() == pytest.approx(0.03 * 120, abs=1e-3)
    assert p[:, 1].max() == pytest.approx(0.97 * 120, abs=1e-3)
    x0, x_last = float(p[:, 0].min()), float(p[:, 0].max())
    seen.clear()
    # a box whose scaled right edge is exactly the first grid column drops that column (inclusive)
    box = np.array([0, 0, x0 / FLOW_SCALE, 240], np.float32)
    background_motion(IMG, IMG, box)
    assert seen["p"][:, 0].min() > x0 + 1e-3
    assert len(seen["p"]) == 24 * 14 - 14


@pytest.mark.parametrize("n_ok,want_none", [(7, True), (8, False)])
def test_background_motion_needs_eight_kept_points(monkeypatch, n_ok, want_none):
    calls = {"n": 0}

    def fake(prev, cur, p0, nxt, **kw):
        calls["n"] += 1
        n = len(p0)
        ok = np.zeros((n, 1), np.uint8)
        ok[:n_ok] = 1
        sign = 1 if calls["n"] % 2 == 1 else -1
        return p0 + sign * 2.0, ok, np.zeros((n, 1), np.float32)
    monkeypatch.setattr("sdb.track.cv2.calcOpticalFlowPyrLK", fake)
    out = background_motion(IMG, IMG, np.zeros((0, 4), np.float32))
    if want_none:
        assert out is None
    else:
        assert np.allclose(out, [2.0, 2.0])


def test_background_motion_fb_check_drops_inconsistent_points(monkeypatch):
    calls = {"n": 0}

    def fake(prev, cur, p0, nxt, **kw):
        calls["n"] += 1
        n = len(p0)
        sign = 1 if calls["n"] % 2 == 1 else -1
        d = np.zeros((n, 2), np.float32)
        d[:, 0] = 3.0
        d[:50, 0] = 40.0 if sign == 1 else -3.0           # 50 points: backward does not return
        return (p0.reshape(-1, 2) + sign * d).reshape(-1, 1, 2), np.ones((n, 1), np.uint8), \
            np.zeros((n, 1), np.float32)
    monkeypatch.setattr("sdb.track.cv2.calcOpticalFlowPyrLK", fake)
    bg = background_motion(IMG, IMG, np.zeros((0, 4), np.float32))
    assert np.allclose(bg, [3.0, 0.0])                    # the 40-px points were dropped (fb 37)
    assert FB_MAX == 1.0


def test_masked_step_person_against_static_background():
    base = _texture(3)
    prev = base.copy()
    cur = base.copy()
    cur[30:90, 34:64] = prev[30:90, 30:60]                # patch moves +4 px (flow scale)
    cur[30:90, 30:34] = _texture(4)[30:90, 30:34]
    box = np.array([60, 60, 220, 180], np.float32)        # flow scale x 30..110, y 30..90
    plain = flow_box(prev, cur, box)[0]
    bg = background_motion(prev, cur, box[None])
    assert np.allclose(bg, [0, 0], atol=0.3)
    nb, conf, fb, masked, _ = masked_flow_box(prev, cur, box, bg, 1.0, 0.25)
    assert masked
    dx_plain = (plain[0] + plain[2]) / 2 - (box[0] + box[2]) / 2
    dx_mask = (nb[0] + nb[2]) / 2 - (box[0] + box[2]) / 2
    assert abs(dx_plain) < 2.0                            # full-res px: LK's median stays near 0
    assert dx_mask == pytest.approx(8.0, abs=1.5)         # 4 flow px = 8 full-res px
    assert conf == flow_box(prev, cur, box)[1]


def test_masked_step_camera_following_all_points_move_with_bg_is_flow_box(monkeypatch):
    prev = _texture(5)
    cur = np.roll(prev, 3, axis=1)
    box = np.array([60, 60, 220, 180], np.float32)
    want = flow_box(prev, cur, box)
    bg = background_motion(prev, cur, box[None])
    got = masked_flow_box(prev, cur, box, bg, 1.0, 0.25)
    assert got[3] is False
    assert np.array_equal(got[0], want[0]) and got[1] == want[1]
    # stubbed: every point moves exactly like bg
    _fake_lk(monkeypatch, _disp(0, (0, 0), d_rest=(3.0, 1.0)))
    got = masked_flow_box(IMG, IMG, EXACT, np.array([3.0, 1.0]), 1.0, 0.25)
    assert got[3] is False
    assert np.array_equal(got[0], flow_box(IMG, IMG, EXACT)[0])


@pytest.mark.parametrize("n_fg,masked", [(16, True), (15, False)])
def test_masked_step_fg_share_threshold_is_inclusive(monkeypatch, n_fg, masked):
    _fake_lk(monkeypatch, _disp(n_fg, (5.0, 0.0)))        # 64 kept, fg_min * 64 = 16
    nb, conf, fb, m, _ = masked_flow_box(IMG, IMG, EXACT, np.zeros(2), 1.0, 0.25)
    assert m is masked
    cx = (nb[0] + nb[2]) / 2 - (EXACT[0] + EXACT[2]) / 2
    assert cx == pytest.approx(10.0 if masked else 0.0)   # median of fg = 5 flow px = 10 full-res
    assert conf == 1.0


@pytest.mark.parametrize("n_fg,masked", [(MIN_POINTS, True), (MIN_POINTS - 1, False)])
def test_masked_step_fg_min_points_floor_is_inclusive(monkeypatch, n_fg, masked):
    _fake_lk(monkeypatch, _disp(n_fg, (5.0, 0.0)))
    assert masked_flow_box(IMG, IMG, EXACT, np.zeros(2), 1.0, 0.01)[3] is masked


def test_masked_step_point_at_bg_tol_is_not_foreground(monkeypatch):
    _fake_lk(monkeypatch, _disp(64, (1.0, 0.0)))          # |d - bg| == bg_tol everywhere
    assert masked_flow_box(IMG, IMG, EXACT, np.zeros(2), 1.0, 0.25)[3] is False
    _fake_lk(monkeypatch, _disp(64, (1.25, 0.0)))
    nb, _, _, m, _ = masked_flow_box(IMG, IMG, EXACT, np.zeros(2), 1.0, 0.25)
    assert m and (nb[0] + nb[2]) / 2 - (EXACT[0] + EXACT[2]) / 2 == pytest.approx(2.5)


def test_masked_step_share_denominator_is_kept_points(monkeypatch):
    calls = {"n": 0}
    fwd = np.zeros((64, 2), np.float32)
    fwd[:10, 0] = 5.0                                     # 10 moving points
    fwd[24:, 0] = 7.0                                     # 40 points whose backward flow is wrong

    def fake(prev, cur, p0, nxt, **kw):
        calls["n"] += 1
        p = p0.reshape(-1, 2).copy()
        if calls["n"] % 2 == 1:
            p += fwd
        else:
            p -= np.where(np.arange(64)[:, None] >= 24, 0.0, fwd)   # 40 points: fb error 7
        return p.reshape(-1, 1, 2).astype(np.float32), np.ones((64, 1), np.uint8), \
            np.zeros((64, 1), np.float32)
    monkeypatch.setattr("sdb.track.cv2.calcOpticalFlowPyrLK", fake)
    nb, conf, fb, m, _ = masked_flow_box(IMG, IMG, EXACT, np.zeros(2), 1.0, 0.25)
    assert conf == pytest.approx(24 / 64)                 # kept = 24; 10 >= 0.25 * 24 = 6
    assert m is True
    assert (nb[0] + nb[2]) / 2 - (EXACT[0] + EXACT[2]) / 2 == pytest.approx(10.0)


def test_masked_step_scale_from_foreground_points_clipped(monkeypatch):
    # fg points spread out by factor 2 (clipped to 1.25), background points still
    calls = {"n": 0}
    xy = np.stack(np.meshgrid(np.linspace(13.5, 41.5, 8), np.linspace(13.5, 41.5, 8)), -1
                  ).reshape(-1, 2).astype(np.float32)
    mv = xy[:, 0] < 22                                    # first 2 columns = 16 points
    fwd = np.zeros((64, 2), np.float32)
    c = xy[mv].mean(axis=0)
    fwd[mv] = (xy[mv] - c) * 1.0                          # about the fg centre: x2 distances

    def fake(prev, cur, p0, nxt, **kw):
        calls["n"] += 1
        sign = 1 if calls["n"] % 2 == 1 else -1
        return (p0.reshape(-1, 2) + sign * fwd).reshape(-1, 1, 2).astype(np.float32), \
            np.ones((64, 1), np.uint8), np.zeros((64, 1), np.float32)
    monkeypatch.setattr("sdb.track.cv2.calcOpticalFlowPyrLK", fake)
    nb, _, _, m, _ = masked_flow_box(IMG, IMG, EXACT, np.zeros(2), 0.5, 0.25)
    assert m
    assert (nb[2] - nb[0]) == pytest.approx((EXACT[2] - EXACT[0]) * 1.25, rel=1e-4)


def _lkb_files(make_dataset, tmp_path, n_frames):
    names = make_dataset(tmp_path, n_seq=1, n_frames=n_frames)
    return sorted((tmp_path / names[0] / "img1").glob("*.jpg")), dict(np.load(tmp_path / f"{names[0]}.npz"))


def test_lkb_requires_cfg(make_dataset, tmp_path):
    files, dets = _lkb_files(make_dataset, tmp_path, 12)
    with pytest.raises(ValueError):
        run_sequence(files, dets, stride_schedule(4), carrier="lkb")


def test_lkb_huge_bg_tol_equals_lk_output_and_counts_no_masked(make_dataset, tmp_path):
    files, dets = _lkb_files(make_dataset, tmp_path, 30)
    base, _ = run_sequence(files, dets, stride_schedule(12), carrier="lk")
    timing = {}
    rows, _ = run_sequence(files, dets, stride_schedule(12), carrier="lkb",
                           carrier_cfg=_lkb_cfg(bg_tol=1e9), timing=timing)
    assert rows == base
    assert timing["masked_steps"] == 0 and timing["dropped_steps"] == 0
    assert timing["lk_steps"] == 3 * 29


def test_lkb_counters_and_background_computed_once_per_frame_from_all_boxes(
        make_dataset, tmp_path, monkeypatch):
    files, dets = _lkb_files(make_dataset, tmp_path, 30)
    # keep only frames 1: the three tracks miss every later call and drop out after call 37
    keep = dets["frame"] == 1
    dets = {**dets, "boxes": dets["boxes"][keep], "scores": dets["scores"][keep],
            "frame": dets["frame"][keep]}
    import sdb.track as trk
    seen = []

    def fake_bg(prev, cur, boxes):
        seen.append(np.array(boxes))
        return None if len(seen) % 2 == 0 else np.zeros(2)
    stepped = []

    def fake_step(prev, cur, box, bg, bg_tol, fg_min):
        stepped.append((bg is None, bg_tol, fg_min))
        return box.copy(), 1.0, np.zeros(64, np.float32), (bg is not None and len(stepped) % 2 == 0), (
            bg is not None and len(stepped) % 4 == 0)
    monkeypatch.setattr(trk, "background_motion", fake_bg)
    monkeypatch.setattr(trk, "masked_flow_box", fake_step)
    timing = {}
    run_sequence(files, dets, stride_schedule(12), carrier="lkb",
                 carrier_cfg=_lkb_cfg(bg_tol=0.7, fg_min=0.4), timing=timing)
    assert len(seen) == 29                                # once per frame t >= 2
    assert all(b.shape == (3, 4) for b in seen)           # all tracks, misses included (calls 13, 25)
    assert len(stepped) == 3 * 29 and all(s[1:] == (0.7, 0.4) for s in stepped)
    assert timing["lk_steps"] == 87
    assert timing["bg_frames"] == 15                      # bg exists on the odd calls 1, 3, ... 29
    assert timing["masked_steps"] == sum(1 for i, s in enumerate(stepped, 1) if not s[0] and i % 2 == 0)
    assert 0 < timing["masked_steps"] < timing["lk_steps"]
    assert timing["dropped_steps"] == sum(1 for i, s in enumerate(stepped, 1) if not s[0] and i % 4 == 0)
    assert 0 < timing["dropped_steps"] < timing["masked_steps"]


def test_lkb_no_tracks_no_background_and_zero_counters(make_dataset, tmp_path, monkeypatch):
    files, dets = _lkb_files(make_dataset, tmp_path, 12)
    dets = {**dets, "boxes": dets["boxes"][:0], "scores": dets["scores"][:0],
            "frame": dets["frame"][:0]}
    import sdb.track as trk
    monkeypatch.setattr(trk, "background_motion", lambda *a: pytest.fail("no tracks"))
    timing = {}
    rows, _ = run_sequence(files, dets, stride_schedule(12), carrier="lkb",
                           carrier_cfg=_lkb_cfg(), timing=timing)
    assert rows == []
    assert (timing["lk_steps"], timing["bg_frames"], timing["masked_steps"],
            timing["dropped_steps"]) == (0, 0, 0, 0)


def test_lkb_step_uses_boxes_before_this_frames_step(make_dataset, tmp_path, monkeypatch):
    files, dets = _lkb_files(make_dataset, tmp_path, 4)
    import sdb.track as trk
    seen = []
    monkeypatch.setattr(trk, "background_motion", lambda p, c, boxes: seen.append(np.array(boxes)))
    monkeypatch.setattr(trk, "masked_flow_box", lambda p, c, box, bg, bt, fm: (
        box + 1.0, 1.0, np.zeros(64, np.float32), False, False))
    run_sequence(files, dets, stride_schedule(12), carrier="lkb", carrier_cfg=_lkb_cfg())
    assert np.allclose(seen[1], seen[0] + 1.0)            # frame 3 sees frame 2's stepped boxes
    assert np.allclose(seen[0], dets["boxes"][dets["frame"] == 1])


def test_masked_step_all_kept_points_foreground_is_masked_but_not_dropped(monkeypatch):
    _fake_lk(monkeypatch, _disp(64, (5.0, 0.0)))          # every kept point is fg
    nb, _, _, masked, dropped = masked_flow_box(IMG, IMG, EXACT, np.zeros(2), 1.0, 0.25)
    assert masked is True and dropped is False
    assert np.array_equal(nb, flow_box(IMG, IMG, EXACT)[0])   # equals plain flow_box


def test_masked_step_some_background_points_dropped_is_masked_and_dropped(monkeypatch):
    _fake_lk(monkeypatch, _disp(30, (5.0, 0.0)))          # 30 fg, 34 dropped
    _, _, _, masked, dropped = masked_flow_box(IMG, IMG, EXACT, np.zeros(2), 1.0, 0.25)
    assert masked is True and dropped is True
    _fake_lk(monkeypatch, _disp(15, (5.0, 0.0)))          # rule does not apply
    assert masked_flow_box(IMG, IMG, EXACT, np.zeros(2), 1.0, 0.25)[3:] == (False, False)


# ---- D15: carrier "lightb" (D13's masked LK step, then D10's light snap; OC-115) ----
from sdb.track import LIGHTB_KEYS, parse_lightb_config  # noqa: E402

D15_ATTEMPT01 = {"carrier": "lightb", "light_model": "mobilenet_v3_large_fpn", "light_score": 0.5,
                 "snap_iou": 0.5, "snap": "replace", "amb_iou": 0.3, "bg_tol": 1.0, "fg_min": 0.25}


def _lbcfg(**kw):
    return {**D15_ATTEMPT01, **kw}


def _write_lb(tmp_path, cfg=None, **kw):
    p = tmp_path / "lb.json"
    p.write_text(json.dumps(cfg if cfg is not None else _lbcfg(**kw)))
    return p


def test_lightb_config_parses(tmp_path):
    cfg, sha = parse_lightb_config(_write_lb(tmp_path))
    assert cfg == D15_ATTEMPT01 and set(LIGHTB_KEYS) == set(D15_ATTEMPT01)
    assert sha == hashlib.sha256((tmp_path / "lb.json").read_bytes()).hexdigest()
    a01 = ROOT / "configs/d15_attempt01.json"
    assert parse_lightb_config(a01) == (D15_ATTEMPT01, hashlib.sha256(a01.read_bytes()).hexdigest())
    assert parse_lightb_config(_write_lb(tmp_path, fg_min=1, bg_tol=2))[0]["fg_min"] == 1


@pytest.mark.parametrize("bad", [
    dict(carrier="light"), dict(carrier="lkb"), dict(bg_tol=0), dict(bg_tol=-1.0),
    dict(bg_tol=float("inf")), dict(bg_tol=True), dict(bg_tol="1"), dict(fg_min=0),
    dict(fg_min=1.5), dict(fg_min=True), dict(light_score=1.5), dict(light_score=True),
    dict(snap_iou=0.0), dict(snap_iou=1.1), dict(snap="mean"), dict(amb_iou=0), dict(amb_iou=1.1),
    dict(amb_iou=True), dict(light_model=3), dict(light_model=""), dict(extra=1),
    dict(consist_scale=1.5), dict(reacq_iou=0.3)])
def test_lightb_config_rejects(tmp_path, bad):
    with pytest.raises(ValueError):
        parse_lightb_config(_write_lb(tmp_path, **bad))


@pytest.mark.parametrize("key", sorted(D15_ATTEMPT01))
def test_lightb_config_missing_key_rejected(tmp_path, key):
    cfg = _lbcfg()
    del cfg[key]
    with pytest.raises(ValueError, match="keys"):
        parse_lightb_config(_write_lb(tmp_path, cfg=cfg))


def test_lightb_requires_light_dets_and_cfg(make_dataset, tmp_path):
    files, dets = _light_setup(make_dataset, tmp_path)
    for kw in (dict(light_dets=None, carrier_cfg=_lbcfg()), dict(light_dets=_light_dets(dets), carrier_cfg=None)):
        with pytest.raises(ValueError):
            run_sequence(files, dets, stride_schedule(4), carrier="lightb", **kw)
    with pytest.raises(ValueError, match="light"):
        run_sequence(files, dets, stride_schedule(4), carrier="lightb",
                     light_dets=_light_dets(dets, n_frames=11), carrier_cfg=_lbcfg())
    with pytest.raises(ValueError, match="snap_hook"):
        run_sequence(files, dets, stride_schedule(4), carrier="lightb", light_dets=_light_dets(dets),
                     carrier_cfg=_lbcfg(), snap_hook=lambda *a: a[6])


def test_lightb_mask_never_taken_equals_light(make_dataset, tmp_path):
    files, dets = _light_setup(make_dataset, tmp_path, n_frames=30)
    ld = _light_dets(dets, shift=1.0, n_frames=30)
    lcfg = {k: v for k, v in D15_ATTEMPT01.items() if k not in ("bg_tol", "fg_min")}
    lcfg["carrier"] = "light"
    tl, tb = {}, {}
    base = run_sequence(files, dets, stride_schedule(12), carrier="light", light_dets=ld,
                        carrier_cfg=lcfg, timing=tl)
    got = run_sequence(files, dets, stride_schedule(12), carrier="lightb", light_dets=ld,
                       carrier_cfg=_lbcfg(fg_min=1.5), timing=tb)   # dict, bypassing the parser
    assert got == base
    assert tb["masked_steps"] == 0 and tb["lk_steps"] > 0
    assert tb["snap_pairs"] == tl["snap_pairs"] > 0 and tb["snap_vetoed"] == tl["snap_vetoed"]


def test_lightb_without_light_boxes_equals_lkb(make_dataset, tmp_path):
    files, dets = _light_setup(make_dataset, tmp_path, n_frames=30)
    empty = _light_dets({k: v[:0] for k, v in dets.items() if k in ("boxes", "scores", "frame")},
                        n_frames=30)
    for bg_tol in (1.0, 1e-3):
        tk, tb = {}, {}
        base = run_sequence(files, dets, stride_schedule(12), carrier="lkb",
                            carrier_cfg=_lkb_cfg(bg_tol=bg_tol), timing=tk)
        got = run_sequence(files, dets, stride_schedule(12), carrier="lightb", light_dets=empty,
                           carrier_cfg=_lbcfg(bg_tol=bg_tol), timing=tb)
        assert got == base
        assert {k: tb[k] for k in ("lk_steps", "bg_frames", "masked_steps", "dropped_steps")} == \
            {k: tk[k] for k in ("lk_steps", "bg_frames", "masked_steps", "dropped_steps")}
    assert tb["masked_steps"] > 0


def test_lightb_snaps_the_masked_step_boxes_on_non_call_frames_only(make_dataset, tmp_path, monkeypatch):
    files, dets = _light_setup(make_dataset, tmp_path, n_frames=13)
    import sdb.track as trk
    monkeypatch.setattr(trk, "flow_box", lambda *a, **k: pytest.fail("plain LK step used"))
    monkeypatch.setattr(trk, "background_motion", lambda p, c, boxes: np.zeros(2))
    stepped = []

    def fake_step(prev, cur, box, bg, bg_tol, fg_min):
        stepped.append((bg_tol, fg_min))
        return box + 1.0, 1.0, np.zeros(64, np.float32), True, False
    monkeypatch.setattr(trk, "masked_flow_box", fake_step)
    seen = []
    real_snap = trk.snap_boxes

    def spy(track_boxes, light_boxes, snap_iou, snap, amb_iou=None, stats=None, detail=None):
        seen.append((np.array(track_boxes), snap_iou, snap, amb_iou))
        return real_snap(track_boxes, light_boxes, snap_iou, snap, amb_iou, stats, detail)
    monkeypatch.setattr(trk, "snap_boxes", spy)
    timing = {}
    run_sequence(files, dets, stride_schedule(12), carrier="lightb",
                 light_dets=_light_dets(dets, shift=50.0, n_frames=13),
                 carrier_cfg=_lbcfg(bg_tol=0.7, fg_min=0.4), timing=timing)
    assert len(stepped) == 3 * 12 and set(stepped) == {(0.7, 0.4)}     # frames 2..13
    assert len(seen) == 11                     # frames 2..12; frames 1 and 13 are calls
    f1 = dets["boxes"][dets["frame"] == 1]
    assert np.allclose(seen[0][0], f1 + 1.0)    # frame 2: the boxes after the masked step
    assert np.allclose(seen[1][0], f1 + 2.0)    # light boxes 50 px away: nothing snapped
    assert all(s[1:] == (0.5, "replace", 0.3) for s in seen)
    assert (timing["lk_steps"], timing["masked_steps"], timing["bg_frames"]) == (36, 36, 12)
    assert timing["snap_pairs"] == 0 and timing["snap_vetoed"] == 0


SB_SEQ = "v_-6Os86HzwCs_c001"     # first sorted SportsMOT train sequence
SB_IMG = ROOT / f"data/sportsmot/train/{SB_SEQ}/img1"
SB_DETS = ROOT / f"runs/dets/sportsmot_train/{SB_SEQ}.npz"
SB_LIGHT = ROOT / f"runs/dets_light/sportsmot_train/{SB_SEQ}.npz"
# sha256 of the tracker file of --tracker light, configs/d10_attempt01.json, stride12 phase 0 on
# SB_SEQ, written by the code at 8052bc2 (before the lightb carrier; D15 Task 1 smoke)
SB_LIGHT_P0_SHA = "3b01c11d75be75f73fac8f7f6f68f034580f03dae7bfa17148b48ac82c19bda0"


@pytest.mark.skipif(not (SB_IMG.is_dir() and SB_DETS.is_file() and SB_LIGHT.is_file()),
                    reason="SportsMOT train sequence or its caches absent")
def test_lightb_mask_never_taken_equals_light_on_a_train_sequence(tmp_path):
    files = sorted(SB_IMG.glob("*.jpg"))
    timing = {}
    rows, _ = run_sequence(files, dict(np.load(SB_DETS)), stride_schedule(12, 0), carrier="lightb",
                           light_dets=dict(np.load(SB_LIGHT)), carrier_cfg=_lbcfg(fg_min=1.5),
                           timing=timing)
    write_mot(rows, tmp_path / "o.txt")
    assert hashlib.sha256((tmp_path / "o.txt").read_bytes()).hexdigest() == SB_LIGHT_P0_SHA
    assert timing["masked_steps"] == 0 and timing["lk_steps"] > 0 and timing["snap_pairs"] > 0


# ---- D16: carrier "sot" (one OpenCV single-object tracker per track; OC-120, OC-121, OC-129) ----
from sdb.track import SOT_KEYS, SOT_MODELS, parse_sot_config  # noqa: E402

D16_ATTEMPT01 = {"carrier": "sot", "model": "vit", "min_score": 0.0}
SOT_DIR = ROOT / "data/models/sot"
needs_sot = pytest.mark.skipif(
    not all((SOT_DIR / f).is_file() for m in SOT_MODELS.values() for f in m),
    reason="data/models/sot model files absent")


def _write_sot(tmp_path, cfg=None, **kw):
    p = tmp_path / "sot.json"
    p.write_text(json.dumps(cfg if cfg is not None else {**D16_ATTEMPT01, **kw}))
    return p


def test_sot_models_pinned():
    assert SOT_MODELS == {
        "vit": {"vittrack_2023sep.onnx":
                "2990f0b7cd44d92afa48cd97db6de7be113fc1d9594fddb74e2725c10478e91d"},
        "nano": {"nanotrack_backbone_sim.onnx":
                 "530bdd0cd00f19afab79a863e71ba71e3312395a5dc9151af675082bdaaa2fc4",
                 "nanotrack_head_sim.onnx":
                 "0d8c0637be849f092cc7236cae02e55c8b9455ebe37ba50601d6115db4247cd9"}}


@needs_sot
def test_sot_config_parses(tmp_path):
    cfg, sha = parse_sot_config(_write_sot(tmp_path))
    assert cfg == D16_ATTEMPT01 and set(SOT_KEYS) == set(D16_ATTEMPT01)
    assert sha == hashlib.sha256((tmp_path / "sot.json").read_bytes()).hexdigest()
    a01 = ROOT / "configs/d16_attempt01.json"
    assert parse_sot_config(a01) == (D16_ATTEMPT01, hashlib.sha256(a01.read_bytes()).hexdigest())
    assert parse_sot_config(_write_sot(tmp_path, model="nano", min_score=0.99))[0]["model"] == "nano"
    assert parse_sot_config(_write_sot(tmp_path, min_score=0))[0]["min_score"] == 0


@needs_sot
@pytest.mark.parametrize("bad", [
    dict(carrier="light"), dict(carrier="SOT"), dict(model="siam"), dict(model=None),
    dict(min_score=1.0), dict(min_score=1), dict(min_score=-0.1), dict(min_score=True),
    dict(min_score=False), dict(min_score="0.5"), dict(min_score=float("nan")), dict(extra=1)])
def test_sot_config_rejects(tmp_path, bad):
    with pytest.raises(ValueError):
        parse_sot_config(_write_sot(tmp_path, **bad))


@pytest.mark.parametrize("key", sorted(D16_ATTEMPT01))
def test_sot_config_missing_key_rejected(tmp_path, key):
    cfg = dict(D16_ATTEMPT01)
    del cfg[key]
    with pytest.raises(ValueError, match="keys"):
        parse_sot_config(_write_sot(tmp_path, cfg=cfg))


@needs_sot
@pytest.mark.parametrize("model", ["vit", "nano"])
def test_sot_model_sha_mismatch_or_missing_rejected(tmp_path, monkeypatch, model):
    import shutil
    import sdb.track as trk
    d = tmp_path / "models"
    d.mkdir()
    for f in SOT_MODELS[model]:
        shutil.copy(SOT_DIR / f, d / f)
    monkeypatch.setattr(trk, "SOT_MODEL_DIR", d)
    cfgp = _write_sot(tmp_path, model=model)
    parse_sot_config(cfgp)                               # exact copies pass
    last = d / sorted(SOT_MODELS[model])[-1]
    last.write_bytes(last.read_bytes() + b"\0")           # one file with a different sha256
    with pytest.raises(ValueError, match="sha256"):
        parse_sot_config(cfgp)
    last.unlink()
    with pytest.raises((ValueError, OSError)):
        parse_sot_config(cfgp)


SQ = 40           # side of the textured square, px
SQ_X0, SQ_Y0 = 60, 100


def _sot_sequence(tmp_path, n_frames=20, step=3):
    """Textured square moving `step` px right per frame on a static textured background (PNG);
    one detection (the square) on every frame, score 0.9."""
    import cv2
    rng = np.random.default_rng(0)
    bg = cv2.GaussianBlur(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8), (5, 5), 0)
    tex = rng.integers(0, 255, (SQ, SQ, 3), dtype=np.uint8)
    files, boxes = [], []
    for t in range(1, n_frames + 1):
        x = SQ_X0 + step * (t - 1)
        img = bg.copy()
        img[SQ_Y0:SQ_Y0 + SQ, x:x + SQ] = tex
        p = tmp_path / f"{t:06d}.png"
        cv2.imwrite(str(p), img)
        files.append(p)
        boxes.append([x, SQ_Y0, x + SQ, SQ_Y0 + SQ])
    dets = dict(boxes=np.array(boxes, np.float32), scores=np.full(n_frames, 0.9, np.float32),
                frame=np.arange(1, n_frames + 1, dtype=np.int32), n_frames=np.int32(n_frames))
    return files, dets


@needs_sot
def test_sot_follows_moving_square(tmp_path):
    files, dets = _sot_sequence(tmp_path)
    timing = {}
    rows, n_calls = run_sequence(files, dets, stride_schedule(100), carrier="sot",
                                 carrier_cfg=D16_ATTEMPT01, timing=timing)
    assert n_calls == 1 and {r[1] for r in rows} == {1} and len(rows) == 20
    f, _, x, y, w, h, c = rows[-1]
    assert f == 20
    want = np.array([SQ_X0 + 3 * 19 + SQ / 2, SQ_Y0 + SQ / 2])        # square centre at frame 20
    got = np.array([x + w / 2, y + h / 2])
    assert np.abs(got - want).max() <= 3.0, (x, y, w, h)    # 57 px travelled
    assert 0.0 <= c <= 1.0 and c != 1.0                   # conf = the tracking score
    assert rows[0][6] == 1.0                               # at init
    assert timing["sot_updates"] == 19 and timing["sot_inits"] == 1
    assert timing["sot_kept"] == 0
    assert len(timing["flow_ms"]) == 20


@needs_sot
def test_sot_min_score_high_keeps_box_and_reinits(tmp_path):
    files, dets = _sot_sequence(tmp_path)
    timing = {}
    rows, _ = run_sequence(files, dets, stride_schedule(100), carrier="sot",
                           carrier_cfg={**D16_ATTEMPT01, "min_score": 0.99}, timing=timing)
    for f, _, x, y, w, h, c in rows:
        assert (x, y, w, h) == (SQ_X0, SQ_Y0, SQ, SQ) and c == 1.0
    assert timing["sot_updates"] == 19 and timing["sot_kept"] == 19
    assert timing["sot_inits"] == 1 + 19                   # the call, then one re-init per rejection


@needs_sot
def test_sot_call_reinits_matched_tracks_on_detection(tmp_path):
    files, dets = _sot_sequence(tmp_path, n_frames=13)
    timing = {}
    rows, n_calls = run_sequence(files, dets, stride_schedule(12), carrier="sot",
                                 carrier_cfg=D16_ATTEMPT01, timing=timing)
    assert n_calls == 2                                   # frames 1 and 13
    last = [r for r in rows if r[0] == 13]
    assert len(last) == 1 and last[0][1] == 1 and last[0][6] == 1.0
    assert last[0][2:6] == (SQ_X0 + 36, SQ_Y0, SQ, SQ)    # the detection box
    assert timing == {**timing, "sot_updates": 12, "sot_inits": 2, "sot_kept": 0}


@needs_sot
def test_sot_does_not_read_gray_frames_and_needs_cfg(tmp_path, monkeypatch):
    import sdb.track as trk
    files, dets = _sot_sequence(tmp_path, n_frames=4)
    with pytest.raises(ValueError):
        run_sequence(files, dets, stride_schedule(12), carrier="sot")
    monkeypatch.setattr(trk, "load_gray_sized", lambda *a, **k: pytest.fail("gray frame read"))
    monkeypatch.setattr(trk, "flow_box", lambda *a, **k: pytest.fail("LK step used"))
    seen = []
    rows, _ = run_sequence(files, dets, lambda st: seen.append(st.image_size) or False,
                           carrier="sot", carrier_cfg=D16_ATTEMPT01)
    assert seen == [(320, 240)] * 3 and len(rows) == 4


@needs_sot
def test_sot_model_checked_again_before_a_run(tmp_path, monkeypatch):
    import sdb.track as trk
    files, dets = _sot_sequence(tmp_path, n_frames=3)
    monkeypatch.setitem(trk.SOT_MODELS, "vit", {"vittrack_2023sep.onnx": "0" * 64})
    with pytest.raises(ValueError, match="sha256"):
        run_sequence(files, dets, stride_schedule(12), carrier="sot", carrier_cfg=D16_ATTEMPT01)


def test_sot_box_to_xywh_rounds_and_clips():
    from sdb.track import sot_xywh
    assert sot_xywh(np.array([10.4, 20.6, 50.5, 60.2], np.float32), (100, 80)) == (10, 21, 41, 39)
    assert sot_xywh(np.array([-5.0, -3.0, 20.0, 10.0], np.float32), (100, 80)) == (0, 0, 20, 10)
    assert sot_xywh(np.array([95.0, 70.0, 130.0, 99.0], np.float32), (100, 80)) == (95, 70, 5, 10)
    assert sot_xywh(np.array([120.0, 90.0, 130.0, 99.0], np.float32), (100, 80)) == (98, 78, 2, 2)
    assert sot_xywh(np.array([30.2, 30.2, 30.3, 30.3], np.float32), (100, 80)) == (30, 30, 2, 2)
    assert sot_xywh(np.array([99.0, 79.0, 100.0, 80.0], np.float32), (100, 80)) == (98, 78, 2, 2)
    assert sot_xywh(np.array([-9.0, -9.0, -1.0, -1.0], np.float32), (100, 80)) == (0, 0, 2, 2)


class _FakeSot:
    """Stands in for an OpenCV tracker: update returns / raises the next scripted outcome; init
    raises cv2.error while the shared init_fail list starts with True (consumed per init)."""
    def __init__(self, script, inits, init_fail):
        self.script, self.inits, self.init_fail = script, inits, init_fail

    def init(self, img, xywh):
        import cv2
        assert all(isinstance(v, int) for v in xywh) and xywh[2] >= 2 and xywh[3] >= 2
        assert min(xywh[:2]) >= 0
        assert xywh[0] + xywh[2] <= img.shape[1] and xywh[1] + xywh[3] <= img.shape[0]
        self.inits.append(xywh)
        if self.init_fail and self.init_fail.pop(0):
            raise cv2.error("init on a degenerate patch")

    def update(self, img):
        out = self.script.pop(0)
        if isinstance(out, Exception):
            raise out
        self.score = out[2]
        return out[0], out[1]

    def getTrackingScore(self):
        return self.score


def _run_fake(tmp_path, monkeypatch, script, init_fail=(), n_frames=None):
    import sdb.track as trk
    files, dets = _sot_sequence(tmp_path, n_frames=n_frames or 1 + len(script))
    inits, init_fail = [], list(init_fail)
    monkeypatch.setattr(trk, "_sot_tracker", lambda model: _FakeSot(script, inits, init_fail))
    timing = {}
    rows, _ = run_sequence(files, dets, stride_schedule(100), carrier="sot",
                           carrier_cfg=D16_ATTEMPT01, timing=timing)
    return rows, inits, timing


@needs_sot
def test_sot_failed_updates_keep_box_and_reinit(tmp_path, monkeypatch):
    import cv2
    script = [(True, (70, 100, 40, 40), 0.8),        # frame 2: taken
              (True, (906, 220, 1, 0), 0.9),         # frame 3: h 0 -> failed (OC-131)
              cv2.error("empty crop"),               # frame 4: raised -> failed
              (False, (80, 100, 40, 40), 0.9),       # frame 5: ok False -> failed
              (True, (0, 100, 40, 0.5), 0.9),        # frame 6: h < 1 -> failed
              (True, (90, 100, 1, 1), 0.9),          # frame 7: 1 x 1 -> failed (OC-132)
              (True, (90, 100, 1, 30), 0.9),         # frame 8: w 1 -> failed
              (True, (76, 100, 2, 2), 0.7)]          # frame 9: 2 x 2 -> taken
    rows, inits, timing = _run_fake(tmp_path, monkeypatch, script)
    boxes = [(r[2], r[3], r[4], r[5], r[6]) for r in rows]
    assert boxes == [(SQ_X0, SQ_Y0, SQ, SQ, 1.0)] + [(70, 100, 40, 40, pytest.approx(0.8))] * 7 + \
        [(76, 100, 2, 2, pytest.approx(0.7))]
    assert inits == [(SQ_X0, SQ_Y0, SQ, SQ)] + [(70, 100, 40, 40)] * 6
    assert (timing["sot_updates"], timing["sot_kept"], timing["sot_inits"],
            timing["sot_init_failed"]) == (8, 6, 7, 0)


@needs_sot
def test_sot_reinit_box_clipped_reported_box_kept(tmp_path, monkeypatch):
    import cv2
    script = [(True, (300, 230, 50, 30), 0.8),       # taken: extends past the 320x240 image
              (True, (318, 238, 1, 1), 0.9),         # 1 x 1: failed, re-init on the kept box
              cv2.error("empty crop")]               # failed: re-init on the kept box, clipped
    rows, inits, timing = _run_fake(tmp_path, monkeypatch, script)
    assert [(r[2], r[3], r[4], r[5]) for r in rows[1:]] == [(300, 230, 50, 30)] * 3
    assert inits[1:] == [(300, 230, 20, 10)] * 2
    assert (timing["sot_kept"], timing["sot_inits"], timing["sot_init_failed"]) == (2, 3, 0)


@needs_sot
def test_sot_init_failure_leaves_track_trackerless_frozen_and_retried(tmp_path, monkeypatch):
    import cv2
    # inits: frame 1 ok; frame 2 (after the failed update) raises; frame 3 (trackerless: frozen,
    # retried) raises; frame 4 (trackerless: frozen, retried) succeeds; frame 5 updates.
    script = [cv2.error("empty crop"),               # frame 2's update
              (True, (80, 100, 40, 40), 0.6)]        # frame 5's update: taken
    rows, inits, timing = _run_fake(tmp_path, monkeypatch, script,
                                    init_fail=[False, True, True, False], n_frames=5)
    boxes = [(r[2], r[3], r[4], r[5], r[6]) for r in rows]
    assert boxes == [(SQ_X0, SQ_Y0, SQ, SQ, 1.0)] * 4 + [(80, 100, 40, 40, pytest.approx(0.6))]
    assert inits == [(SQ_X0, SQ_Y0, SQ, SQ)] * 4     # every retry on the kept box
    assert (timing["sot_updates"], timing["sot_kept"], timing["sot_inits"],
            timing["sot_init_failed"]) == (4, 3, 2, 2)
    assert script == []


@needs_sot
def test_sot_trackerless_track_matched_at_call_inits_on_detection(tmp_path, monkeypatch):
    import cv2
    import sdb.track as trk
    files, dets = _sot_sequence(tmp_path, n_frames=13)
    inits, init_fail = [], [False, True] + [True] * 11      # every retry fails until the call
    script = [cv2.error("empty crop")]
    monkeypatch.setattr(trk, "_sot_tracker", lambda model: _FakeSot(script, inits, init_fail))
    timing = {}
    rows, _ = run_sequence(files, dets, stride_schedule(12), carrier="sot",
                           carrier_cfg=D16_ATTEMPT01, timing=timing)
    # frame 2: failed update, re-init raises; frames 3..13: trackerless, frozen, retry raises
    # (11); frame 13 call: matched, init on the detection box succeeds (init_fail exhausted)
    assert inits[-1] == (SQ_X0 + 36, SQ_Y0, SQ, SQ)        # the call frame's detection box
    assert [r[2:6] for r in rows if r[0] == 13] == [(SQ_X0 + 36, SQ_Y0, SQ, SQ)]
    assert [r[2:6] for r in rows if r[0] < 13] == [(SQ_X0, SQ_Y0, SQ, SQ)] * 12   # frozen
    assert (timing["sot_updates"], timing["sot_kept"], timing["sot_inits"],
            timing["sot_init_failed"]) == (12, 12, 2, 12)
    assert init_fail == []


# ---- D17: carrier "sotg" ("sot" plus an LK fallback for overlapping tracks; OC-135, OC-136) ----
from sdb.track import SOTG_KEYS, parse_sotg_config  # noqa: E402

D17_ATTEMPT01 = {"carrier": "sotg", "model": "nano", "min_score": 0.0, "amb_iou": 0.3}


def _write_sotg(tmp_path, cfg=None, **kw):
    p = tmp_path / "sotg.json"
    p.write_text(json.dumps(cfg if cfg is not None else {**D17_ATTEMPT01, **kw}))
    return p


@needs_sot
def test_sotg_config_parses(tmp_path):
    a01 = ROOT / "configs/d17_attempt01.json"
    assert parse_sotg_config(a01) == (D17_ATTEMPT01, hashlib.sha256(a01.read_bytes()).hexdigest())
    assert set(SOTG_KEYS) == set(D17_ATTEMPT01)
    assert parse_sotg_config(_write_sotg(tmp_path, model="vit", amb_iou=0.99))[0]["amb_iou"] == 0.99


@needs_sot
@pytest.mark.parametrize("bad", [
    dict(carrier="sot"), dict(carrier="light"), dict(model="siam"), dict(min_score=1.0),
    dict(min_score=-0.1), dict(min_score=True), dict(min_score="0.5"),
    dict(amb_iou=0), dict(amb_iou=0.0), dict(amb_iou=1.0), dict(amb_iou=1), dict(amb_iou=1.5),
    dict(amb_iou=-0.3), dict(amb_iou=True), dict(amb_iou=False), dict(amb_iou="0.3"),
    dict(amb_iou=None), dict(amb_iou=float("nan")), dict(extra=1)])
def test_sotg_config_rejects(tmp_path, bad):
    with pytest.raises(ValueError):
        parse_sotg_config(_write_sotg(tmp_path, **bad))


@pytest.mark.parametrize("key", sorted(D17_ATTEMPT01))
def test_sotg_config_missing_key_rejected(tmp_path, key):
    cfg = dict(D17_ATTEMPT01)
    del cfg[key]
    with pytest.raises(ValueError, match="keys"):
        parse_sotg_config(_write_sotg(tmp_path, cfg=cfg))


@needs_sot
def test_sotg_model_sha_mismatch_rejected(tmp_path, monkeypatch):
    import sdb.track as trk
    monkeypatch.setitem(trk.SOT_MODELS, "nano", {"nanotrack_head_sim.onnx": "0" * 64})
    with pytest.raises(ValueError, match="sha256"):
        parse_sotg_config(_write_sotg(tmp_path))


def _crossing_sequence(tmp_path, n_frames=24):
    """Two textured squares crossing horizontally (they overlap in the middle frames) and a third
    static one; detections of all three on every frame, score 0.9."""
    import cv2
    rng = np.random.default_rng(1)
    bg = cv2.GaussianBlur(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8), (5, 5), 0)
    texs = [rng.integers(0, 255, (SQ, SQ, 3), dtype=np.uint8) for _ in range(3)]
    files, boxes, frame = [], [], []
    for t in range(1, n_frames + 1):
        xs = [(40 + 8 * (t - 1), 90), (240 - 8 * (t - 1), 100), (140, 180)]
        img = bg.copy()
        for (x, y), tex in zip(xs, texs):
            img[y:y + SQ, x:x + SQ] = tex
            boxes.append([x, y, x + SQ, y + SQ])
            frame.append(t)
        p = tmp_path / f"{t:06d}.png"
        cv2.imwrite(str(p), img)
        files.append(p)
    n = len(boxes)
    dets = dict(boxes=np.array(boxes, np.float32), scores=np.full(n, 0.9, np.float32),
                frame=np.array(frame, np.int32), n_frames=np.int32(n_frames))
    return files, dets


@needs_sot
@pytest.mark.parametrize("model", ["nano", "vit"])
def test_sotg_without_ambiguity_equals_sot(tmp_path, model):
    """OC-136 golden: amb_iou above 1 (a dict; the parser rejects it) never fires -> "sot"."""
    files, dets = _crossing_sequence(tmp_path)
    t_sot, t_sotg = {}, {}
    sot_cfg = {"carrier": "sot", "model": model, "min_score": 0.0}
    rows_sot, n_sot = run_sequence(files, dets, stride_schedule(12), carrier="sot",
                                   carrier_cfg=sot_cfg, timing=t_sot)
    rows_g, n_g = run_sequence(files, dets, stride_schedule(12), carrier="sotg",
                               carrier_cfg={**sot_cfg, "carrier": "sotg", "amb_iou": 1.5},
                               timing=t_sotg)
    assert n_g == n_sot and len(rows_g) == len(rows_sot)
    w_sot, w_g = tmp_path / "sot.txt", tmp_path / "sotg.txt"
    write_mot(rows_sot, w_sot)
    write_mot(rows_g, w_g)
    assert w_g.read_bytes() == w_sot.read_bytes()
    assert t_sotg.pop("sotg_ambiguous") == 0
    t_sot.pop("flow_ms"), t_sotg.pop("flow_ms")
    assert t_sotg == t_sot


@needs_sot
def test_sotg_crossing_fires_and_differs_from_sot(tmp_path):
    files, dets = _crossing_sequence(tmp_path)
    t_g = {}
    rows_sot, _ = run_sequence(files, dets, stride_schedule(12), carrier="sot",
                               carrier_cfg={"carrier": "sot", "model": "nano", "min_score": 0.0})
    rows_g, _ = run_sequence(files, dets, stride_schedule(12), carrier="sotg",
                             carrier_cfg=D17_ATTEMPT01, timing=t_g)
    assert t_g["sotg_ambiguous"] > 0 and t_g["sotg_ambiguous"] % 2 == 0   # both of each pair
    assert rows_g != rows_sot
    assert (t_g["sot_inits"] + t_g["sot_init_failed"]
            == t_g["sot_kept"] + t_g["sotg_ambiguous"] + 3 + 3)   # calls 1 and 13: 3 dets each


def _three_squares(tmp_path, n_frames=2):
    """Three static textured squares, detections of all three on every frame."""
    import cv2
    rng = np.random.default_rng(2)
    bg = cv2.GaussianBlur(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8), (5, 5), 0)
    xy = [(60, 100), (160, 100), (250, 20)]
    img = bg.copy()
    for x, y in xy:
        img[y:y + SQ, x:x + SQ] = rng.integers(0, 255, (SQ, SQ, 3), dtype=np.uint8)
    files = []
    for t in range(1, n_frames + 1):
        p = tmp_path / f"{t:06d}.png"
        cv2.imwrite(str(p), img)
        files.append(p)
    boxes = [[x, y, x + SQ, y + SQ] for _ in range(n_frames) for x, y in xy]
    dets = dict(boxes=np.array(boxes, np.float32), scores=np.full(len(boxes), 0.9, np.float32),
                frame=np.repeat(np.arange(1, n_frames + 1), 3).astype(np.int32),
                n_frames=np.int32(n_frames))
    return files, dets, [np.array([x, y, x + SQ, y + SQ], np.float32) for x, y in xy]


def _run_fake_sotg(tmp_path, monkeypatch, script, n_frames=2, init_fail=(), amb_iou=0.3):
    import sdb.track as trk
    files, dets, boxes0 = _three_squares(tmp_path, n_frames)
    inits, init_fail = [], list(init_fail)
    monkeypatch.setattr(trk, "_sot_tracker", lambda model: _FakeSot(script, inits, init_fail))
    timing = {}
    rows, _ = run_sequence(files, dets, stride_schedule(100), carrier="sotg",
                           carrier_cfg={**D17_ATTEMPT01, "amb_iou": amb_iou}, timing=timing)
    return files, boxes0, rows, inits, timing


@needs_sot
def test_sotg_overlapping_tracks_take_lk_box_and_reinit(tmp_path, monkeypatch):
    from sdb.track import flow_box, load_gray, sot_xywh
    # frame 2 updates, in track order: A and B jump onto each other (IoU 0.6), C moves alone
    script = [(True, (100, 100, 40, 40), 0.8), (True, (110, 100, 40, 40), 0.7),
              (True, (250, 22, 40, 40), 0.9)]
    files, boxes0, rows, inits, timing = _run_fake_sotg(tmp_path, monkeypatch, script)
    g1, g2 = load_gray(files[0]), load_gray(files[1])
    lk = [flow_box(g1, g2, b)[:2] for b in boxes0[:2]]      # LK from the box before the update
    f2 = {r[1]: r for r in rows if r[0] == 2}
    for tid, (box, conf) in zip((1, 2), lk):
        x1, y1, x2, y2 = box
        assert f2[tid][2:6] == (x1, y1, x2 - x1, y2 - y1) and f2[tid][6] == conf
        assert abs(x1 - boxes0[tid - 1][0]) < 1.0             # static squares: LK stays put
    assert f2[3][2:7] == (250, 22, 40, 40, pytest.approx(0.9))   # C keeps its tracker box
    size = (320, 240)
    assert inits == [sot_xywh(b, size) for b in boxes0] + [sot_xywh(b, size) for b, _ in lk]
    assert timing["sotg_ambiguous"] == 2
    assert (timing["sot_updates"], timing["sot_kept"], timing["sot_inits"],
            timing["sot_init_failed"]) == (3, 0, 5, 0)
    assert script == []


@needs_sot
def test_sotg_pass_uses_post_update_boxes_once(tmp_path, monkeypatch):
    """A failed update keeps its box (OC-129 re-init); if the kept box overlaps another track's
    updated box both are ambiguous and the failed one is initialised a second time on its LK box."""
    import cv2
    from sdb.track import flow_box, load_gray, sot_xywh
    # A fails (kept at (60,100,100,140)); B jumps onto A's kept box (IoU 0.6); C alone
    script = [cv2.error("empty crop"), (True, (70, 100, 40, 40), 0.7),
              (True, (250, 20, 40, 40), 0.9)]
    files, boxes0, rows, inits, timing = _run_fake_sotg(tmp_path, monkeypatch, script)
    g1, g2 = load_gray(files[0]), load_gray(files[1])
    lk = [flow_box(g1, g2, b)[:2] for b in boxes0[:2]]
    size = (320, 240)
    assert inits == ([sot_xywh(b, size) for b in boxes0] + [sot_xywh(boxes0[0], size)]
                     + [sot_xywh(b, size) for b, _ in lk])
    f2 = {r[1]: r for r in rows if r[0] == 2}
    assert f2[1][6] == lk[0][1] and f2[2][6] == lk[1][1]
    assert timing["sotg_ambiguous"] == 2
    assert (timing["sot_updates"], timing["sot_kept"], timing["sot_inits"],
            timing["sot_init_failed"]) == (3, 1, 6, 0)


@needs_sot
def test_sotg_single_pass_on_post_update_boxes(tmp_path, monkeypatch):
    """The pass is computed once from the post-update boxes: C jumps onto A's old place without
    touching A's or B's updated box, so it is not ambiguous and keeps its tracker box, although A's
    LK box then lands on it."""
    script = [(True, (100, 100, 40, 40), 0.8), (True, (110, 100, 40, 40), 0.7),
              (True, (60, 100, 40, 40), 0.9)]
    files, boxes0, rows, inits, timing = _run_fake_sotg(tmp_path, monkeypatch, script)
    f2 = {r[1]: r for r in rows if r[0] == 2}
    assert f2[3][2:7] == (60, 100, 40, 40, pytest.approx(0.9))
    assert abs(f2[1][2] - 60) < 1.0                           # A's LK box is on C
    assert timing["sotg_ambiguous"] == 2 and len(inits) == 5


@needs_sot
def test_sotg_lk_reinit_failure_leaves_track_trackerless(tmp_path, monkeypatch):
    """OC-132 on the ambiguity re-init: an init that raises leaves the track without a tracker; on
    the next frame it does not move and init is retried on its box."""
    script = [(True, (100, 100, 40, 40), 0.8), (True, (110, 100, 40, 40), 0.7),
              (True, (250, 22, 40, 40), 0.9),
              # frame 3: A trackerless (no update popped); B and C update apart
              (True, (160, 100, 40, 40), 0.6), (True, (250, 24, 40, 40), 0.9)]
    # init order: 3 call inits ok, A's LK re-init raises, B's LK re-init ok, A's retry on frame 3 ok
    files, boxes0, rows, inits, timing = _run_fake_sotg(
        tmp_path, monkeypatch, script, n_frames=3, init_fail=[False] * 3 + [True, False, False])
    f2 = {r[1]: r for r in rows if r[0] == 2}
    f3 = {r[1]: r for r in rows if r[0] == 3}
    assert f3[1][2:7] == f2[1][2:7]                           # frozen with its LK box and conf
    assert f3[2][2:7] == (160, 100, 40, 40, pytest.approx(0.6))
    assert timing["sotg_ambiguous"] == 2
    assert (timing["sot_updates"], timing["sot_kept"], timing["sot_inits"],
            timing["sot_init_failed"]) == (6, 1, 5, 1)
    assert script == []


@needs_sot
def test_sotg_reads_each_frame_once_gray_and_bgr(tmp_path, monkeypatch):
    import cv2
    import sdb.track as trk
    files, dets = _sot_sequence(tmp_path, n_frames=4)
    with pytest.raises(ValueError):
        run_sequence(files, dets, stride_schedule(12), carrier="sotg")
    grey, bgr = [], []
    real_gray, real_imread = trk.load_gray_sized, cv2.imread
    monkeypatch.setattr(trk, "load_gray_sized",
                        lambda p, *a, **k: grey.append(p) or real_gray(p, *a, **k))
    monkeypatch.setattr(trk.cv2, "imread", lambda p, *a: bgr.append((p, a)) or real_imread(p, *a))
    seen = []
    rows, _ = run_sequence(files, dets, lambda st: seen.append(st.image_size) or False,
                           carrier="sotg", carrier_cfg=D17_ATTEMPT01)
    assert grey == files
    assert [b for b in bgr if b[1] != (cv2.IMREAD_GRAYSCALE,)] == [
        (str(p), (cv2.IMREAD_COLOR,)) for p in files]
    assert seen == [(320, 240)] * 3 and len(rows) == 4


@needs_sot
def test_sotg_model_checked_again_before_a_run(tmp_path, monkeypatch):
    import sdb.track as trk
    files, dets = _sot_sequence(tmp_path, n_frames=3)
    monkeypatch.setitem(trk.SOT_MODELS, "nano", {"nanotrack_head_sim.onnx": "0" * 64})
    with pytest.raises(ValueError, match="sha256"):
        run_sequence(files, dets, stride_schedule(12), carrier="sotg", carrier_cfg=D17_ATTEMPT01)


# ---- D18: carrier "lights" (D10's light carrier, the snap only where since is in light_at; OC-141, OC-142) ----
from sdb.track import LIGHTS_KEYS, parse_lights_config  # noqa: E402

D18_ATTEMPT01 = {"carrier": "lights", "light_model": "mobilenet_v3_large_fpn", "light_score": 0.5,
                 "snap_iou": 0.5, "snap": "replace", "amb_iou": 0.3, "light_at": [6]}


def _lscfg(**kw):
    return {**D18_ATTEMPT01, **kw}


def _write_ls(tmp_path, cfg=None, **kw):
    p = tmp_path / "ls.json"
    p.write_text(json.dumps(cfg if cfg is not None else _lscfg(**kw)))
    return p


def test_lights_config_parses(tmp_path):
    cfg, sha = parse_lights_config(_write_ls(tmp_path))
    assert cfg == D18_ATTEMPT01 and set(LIGHTS_KEYS) == set(D18_ATTEMPT01)
    a01 = ROOT / "configs/d18_attempt01.json"
    d10 = json.loads((ROOT / "configs/d10_attempt01.json").read_text())
    assert parse_lights_config(a01) == (D18_ATTEMPT01, hashlib.sha256(a01.read_bytes()).hexdigest())
    assert json.loads(a01.read_text()) == {**d10, "carrier": "lights", "light_at": [6]}
    assert parse_lights_config(_write_ls(tmp_path, light_at=[1, 2, 11]))[0]["light_at"] == [1, 2, 11]


@pytest.mark.parametrize("bad", [
    {"carrier": "light"}, {"carrier": "lightb"}, {"light_model": ""}, {"light_score": 1.5},
    {"snap_iou": 0}, {"snap": "x"}, {"amb_iou": 0}, {"amb_iou": True},
    {"light_at": []}, {"light_at": [3, 2]}, {"light_at": [2, 2]}, {"light_at": [0, 3]},
    {"light_at": [12]}, {"light_at": [True]}, {"light_at": [1, True]}, {"light_at": [2.0]},
    {"light_at": 6}, {"light_at": "6"}, {"light_at": None},
    {"consist_scale": 2.0}, {"reacq_iou": 0.3}, {"extra": 1}])
def test_lights_config_rejects(tmp_path, bad):
    with pytest.raises(ValueError):
        parse_lights_config(_write_ls(tmp_path, **bad))


@pytest.mark.parametrize("key", LIGHTS_KEYS)
def test_lights_config_missing_key_rejected(tmp_path, key):
    cfg = _lscfg()
    del cfg[key]
    with pytest.raises(ValueError):
        parse_lights_config(_write_ls(tmp_path, cfg=cfg))


def test_lights_requires_light_dets_and_cfg(make_dataset, tmp_path):
    files, dets = _light_setup(make_dataset, tmp_path)
    for kw in (dict(light_dets=None, carrier_cfg=_lscfg()), dict(light_dets=_light_dets(dets), carrier_cfg=None)):
        with pytest.raises(ValueError):
            run_sequence(files, dets, stride_schedule(4), carrier="lights", **kw)
    with pytest.raises(ValueError, match="light"):
        run_sequence(files, dets, stride_schedule(4), carrier="lights",
                     light_dets=_light_dets(dets, n_frames=11), carrier_cfg=_lscfg())


def test_lights_all_offsets_equal_light_on_a_synthetic_sequence(make_dataset, tmp_path):
    files, dets = _light_setup(make_dataset, tmp_path, n_frames=30)
    ld = _light_dets(dets, shift=3.0, n_frames=30)
    out = []
    for carrier, cfg in (("light", _lcfg(amb_iou=0.3)), ("lights", _lscfg(light_at=list(range(1, 12))))):
        timing = {}
        rows, n = run_sequence(files, dets, stride_schedule(12), carrier=carrier, light_dets=ld,
                               carrier_cfg=cfg, timing=timing)
        write_mot(rows, tmp_path / f"{carrier}.txt")
        timing.pop("flow_ms")
        out.append((n, timing))
    assert (tmp_path / "light.txt").read_bytes() == (tmp_path / "lights.txt").read_bytes()
    assert out[0] == out[1] and out[0][1]["light_frames"] == 27   # frames 2..30 minus the calls 13 and 25
    assert out[0][1]["snap_pairs"] > 0


def test_light_counts_every_non_call_frame_from_2_as_light_frames(make_dataset, tmp_path):
    files, dets = _light_setup(make_dataset, tmp_path, n_frames=13)
    empty = {**_light_dets(dets, n_frames=13), "boxes": np.zeros((0, 4), np.float32),
             "scores": np.zeros(0, np.float32), "frame": np.zeros(0, np.int32)}
    timing = {}
    run_sequence(files, dets, stride_schedule(12), carrier="light", light_dets=empty,
                 carrier_cfg=_lcfg(), timing=timing)
    assert timing["light_frames"] == 11          # frames 2..12; 1 and 13 are calls, no light boxes


def test_lights_snaps_only_where_since_is_in_light_at(make_dataset, tmp_path, monkeypatch):
    files, dets = _light_setup(make_dataset, tmp_path, n_frames=25)
    import sdb.track as trk
    real_snap, seen = trk.snap_boxes, []

    def spy(track_boxes, *a, **k):
        seen.append(len(seen))
        return real_snap(track_boxes, *a, **k)
    monkeypatch.setattr(trk, "snap_boxes", spy)
    ld = _light_dets(dets, shift=2.0, n_frames=25)
    timing = {}
    rows, _ = run_sequence(files, dets, stride_schedule(12), carrier="lights", light_dets=ld,
                           carrier_cfg=_lscfg(light_at=[6]), timing=timing)
    assert len(seen) == 2                        # frames 7 and 19 only (calls at 1, 13, 25)
    assert timing["light_frames"] == 2
    m = np.isin(ld["frame"], [7, 19])            # "light" on a cache holding just those frames
    only = {**ld, "boxes": ld["boxes"][m], "scores": ld["scores"][m], "frame": ld["frame"][m]}
    want, _ = run_sequence(files, dets, stride_schedule(12), carrier="light", light_dets=only,
                           carrier_cfg=_lcfg(amb_iou=0.3))
    assert rows == want


def test_lights_light_frames_counts_without_tracks_or_light_boxes(make_dataset, tmp_path):
    files, dets = _light_setup(make_dataset, tmp_path, n_frames=25)
    nodets = {**dets, "boxes": dets["boxes"][:0], "scores": dets["scores"][:0],
              "frame": dets["frame"][:0]}
    timing = {}
    rows, _ = run_sequence(files, nodets, stride_schedule(12), carrier="lights",
                           light_dets=_light_dets(nodets, n_frames=25),
                           carrier_cfg=_lscfg(light_at=[6, 11]), timing=timing)
    assert rows == [] and timing["light_frames"] == 4   # since 6 and 11 in each of two windows


def test_lights_snap_stats_only_on_light_at_frames(make_dataset, tmp_path):
    files, dets = _light_setup(make_dataset, tmp_path, n_frames=13)
    ld = _light_dets(dets, shift=2.0, n_frames=13)
    t6, t_all = {}, {}
    run_sequence(files, dets, stride_schedule(12), carrier="lights", light_dets=ld,
                 carrier_cfg=_lscfg(light_at=[6]), timing=t6)
    run_sequence(files, dets, stride_schedule(12), carrier="lights", light_dets=ld,
                 carrier_cfg=_lscfg(light_at=list(range(1, 12))), timing=t_all)
    assert t6["light_frames"] == 1 and t_all["light_frames"] == 11
    assert 0 < t6["snap_pairs"] < t_all["snap_pairs"]


@pytest.mark.skipif(not (SB_IMG.is_dir() and SB_DETS.is_file() and SB_LIGHT.is_file()),
                    reason="SportsMOT train sequence or its caches absent")
def test_lights_all_offsets_equal_light_on_a_train_sequence(tmp_path):
    files = sorted(SB_IMG.glob("*.jpg"))
    tl, ts = {}, {}
    rows, _ = run_sequence(files, dict(np.load(SB_DETS)), stride_schedule(12, 0), carrier="lights",
                           light_dets=dict(np.load(SB_LIGHT)),
                           carrier_cfg=_lscfg(light_at=list(range(1, 12))), timing=ts)
    write_mot(rows, tmp_path / "o.txt")
    assert hashlib.sha256((tmp_path / "o.txt").read_bytes()).hexdigest() == SB_LIGHT_P0_SHA
    run_sequence(files, dict(np.load(SB_DETS)), stride_schedule(12, 0), carrier="light",
                 light_dets=dict(np.load(SB_LIGHT)), carrier_cfg=_lcfg(amb_iou=0.3), timing=tl)
    assert ts["light_frames"] == tl["light_frames"] > 0 and ts["snap_pairs"] == tl["snap_pairs"]


# --- D23: det_score parameter ---

def test_det_score_default_is_det_score_and_identical(make_dataset, tmp_path):
    import inspect
    from sdb.track import DET_SCORE
    assert inspect.signature(run_sequence).parameters["det_score"].default == DET_SCORE == 0.5
    names = make_dataset(tmp_path, n_seq=1, n_frames=12)
    files = sorted((tmp_path / names[0] / "img1").glob("*.jpg"))
    dets = dict(np.load(tmp_path / f"{names[0]}.npz"))
    a = run_sequence(files, dets, stride_schedule(4))
    b = run_sequence(files, dets, stride_schedule(4), det_score=0.5)
    assert a == b and len(a[0]) > 0


def test_det_score_high_drops_detections(make_dataset, tmp_path):
    names = make_dataset(tmp_path, n_seq=1, n_frames=12)
    files = sorted((tmp_path / names[0] / "img1").glob("*.jpg"))
    dets = dict(np.load(tmp_path / f"{names[0]}.npz"))
    dets["scores"] = dets["scores"].copy()
    dets["scores"][::3] = 0.97                     # one of the three boxes per frame stays
    lo, _ = run_sequence(files, dets, stride_schedule(4))
    hi, _ = run_sequence(files, dets, stride_schedule(4), det_score=0.95)
    assert len({r[1] for r in hi}) < len({r[1] for r in lo})
    assert len(hi) < len(lo)
