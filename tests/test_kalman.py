from pathlib import Path

import cv2
import numpy as np

from sdb.kalman import (KalmanXYAH, KTrack, run_sequence_kf, xyah_to_xyxy,
                        xyxy_to_xyah)
from sdb.track import stride_schedule


def make_dets(n=40, boxes=3):
    fr, bx, sc = [], [], []
    for t in range(1, n + 1):
        for k in range(boxes):
            x = 50 + 200 * k + 2 * t
            fr.append(t)
            bx.append([x, 100, x + 60, 220])
            sc.append(0.9)
    return {"frame": np.array(fr), "boxes": np.array(bx, np.float32),
            "scores": np.array(sc, np.float32), "n_frames": n}


def fake_files(n=40):
    return [Path(f"/nonexistent/{i:06d}.jpg") for i in range(1, n + 1)]


def test_xyah_roundtrip():
    b = np.array([10, 20, 50, 120], np.float64)
    assert np.allclose(xyah_to_xyxy(xyxy_to_xyah(b)), b, atol=1e-6)


def test_initiate_cov():
    kf = KalmanXYAH()
    mean, cov = kf.initiate(np.array([50.0, 50.0, 0.5, 100.0]))
    assert mean.shape == (8,) and cov.shape == (8, 8)
    assert np.isclose(cov[0, 0], (2 * 100 / 20) ** 2)
    assert np.isclose(cov[4, 4], (10 * 100 / 160) ** 2)
    assert np.isclose(cov[2, 2], 1e-4)


def test_predict_constant_velocity():
    kf = KalmanXYAH()
    mean, cov = kf.initiate(np.array([50.0, 50.0, 0.5, 100.0]))
    mean[4] = 3.0
    m2, c2 = kf.predict(mean, cov)
    assert np.isclose(m2[0] - mean[0], 3.0)
    assert c2[0, 0] > cov[0, 0]


def test_update_pulls_to_measurement():
    kf = KalmanXYAH()
    mean, cov = kf.initiate(np.array([50.0, 50.0, 0.5, 100.0]))
    mean, cov = kf.predict(mean, cov)
    m2, c2 = kf.update(mean, cov, np.array([60.0, 50.0, 0.5, 100.0]))
    assert 0 < m2[0] - mean[0] < 10
    assert c2[0, 0] < cov[0, 0]


def test_stride_rows_deterministic():
    dets, files = make_dets(), fake_files()
    r1, n1 = run_sequence_kf(files, dets, stride_schedule(16, 0))
    r2, n2 = run_sequence_kf(files, dets, stride_schedule(16, 0))
    assert r1 == r2 and n1 == n2 == 3
    assert len(r1) > 0


class Stub:
    def on_frame(self, t, frame_path, tracks):
        return [0.0] * len(tracks)

    def on_match(self, t, frame_path, pairs):
        pass


def test_signal_does_not_change_rows(tmp_path):
    dets = make_dets()
    files = []
    for i in range(1, 41):
        p = tmp_path / f"{i:06d}.jpg"
        cv2.imwrite(str(p), np.zeros((480, 640, 3), np.uint8))
        files.append(p)
    a, na = run_sequence_kf(files, dets, stride_schedule(16, 0))
    b, nb = run_sequence_kf(files, dets, stride_schedule(16, 0), signal=Stub())
    assert a == b and na == nb


def test_signal_calls_and_timing(tmp_path):
    seen = {"frames": [], "matches": []}

    class Rec(Stub):
        def on_frame(self, t, frame_path, tracks):
            seen["frames"].append(t)
            return [0.5] * len(tracks)

        def on_match(self, t, frame_path, pairs):
            seen["matches"].append((t, len(pairs)))

    files = []
    for i in range(1, 41):
        p = tmp_path / f"{i:06d}.jpg"
        cv2.imwrite(str(p), np.zeros((48, 64, 3), np.uint8))
        files.append(p)
    timing = {}
    run_sequence_kf(files, make_dets(), stride_schedule(16, 0), signal=Rec(), timing=timing)
    assert seen["frames"] == list(range(2, 41))
    assert seen["matches"] == [(1, 3), (17, 3), (33, 3)]
    assert len(timing["kalman_ms"]) == 40


def test_empty_call_frame():
    dets = make_dets(40)
    keep = ~np.isin(dets["frame"], [17, 33, 49])
    dets = {**dets, "frame": dets["frame"][keep], "boxes": dets["boxes"][keep],
            "scores": dets["scores"][keep]}
    # calls at 1, 17, 33: tracks created at 1, missed at 17 and 33 -> misses 2, still alive
    rows, n = run_sequence_kf(fake_files(), dets, stride_schedule(16, 0))
    assert n == 3
    assert not any(r[0] >= 17 for r in rows)  # unconfirmed tracks are not reported
    # calls at 1, 17, 33, 49, 65; detections only at 1 and 65: the three
    # original tracks miss 3 consecutive calls and are gone at 65
    dets2 = make_dets(65)
    keep = np.isin(dets2["frame"], [1, 65])
    dets2 = {**dets2, "frame": dets2["frame"][keep], "boxes": dets2["boxes"][keep],
             "scores": dets2["scores"][keep]}
    rows, n = run_sequence_kf(fake_files(65), dets2, stride_schedule(16, 0))
    assert n == 5
    old = {r[1] for r in rows if r[0] < 17}
    assert old == {1, 2, 3}
    late = {r[1] for r in rows if r[0] >= 65}
    assert late and not (late & old)


def test_shrinking_track_reported_finite():
    # detections shrink 20 px in h per frame on frames 1-3, then no more calls
    fr, bx = [], []
    for t, h in [(1, 100), (2, 80), (3, 60)]:
        fr.append(t)
        bx.append([100, 100, 160, 100 + h])
    dets = {"frame": np.array(fr), "boxes": np.array(bx, np.float32),
            "scores": np.array([0.9] * 3, np.float32), "n_frames": 30}
    rows, n = run_sequence_kf(fake_files(30), dets, lambda st: st.frame <= 3)
    assert n == 3
    assert rows
    assert max(r[0] for r in rows) < 30  # track stops being reported once h <= 1
    for r in rows:
        assert np.isfinite(r[2:6]).all() and r[4] > 0 and r[5] > 1
    # last reported frame is before the frame where predicted h first reaches <= 1
    kf = KalmanXYAH()
    mean, cov = kf.initiate(xyxy_to_xyah(np.array(bx[0], np.float64)))
    for k in (1, 2):
        mean, cov = kf.predict(mean, cov)
        mean, cov = kf.update(mean, cov, xyxy_to_xyah(np.array(bx[k], np.float64)))
    t = 3
    while mean[3] > 1.0:
        mean, cov = kf.predict(mean, cov)
        t += 1
    assert max(r[0] for r in rows) < t
