import inspect
import json

import numpy as np
import pytest

from sdb import policy
from sdb.policy import FeatureState, box_error, features, load_gt
from sdb.track import FrameState


def fs(frame, since, boxes=(), confs=None, ids=None, fb=None, size=(1000, 500)):
    b = np.array(boxes, np.float32).reshape(-1, 4)
    n = len(b)
    return FrameState(
        frame=frame, frames_since_call=since,
        track_confs=list(confs if confs is not None else [0.9] * n),
        track_boxes=b, track_ids=list(ids if ids is not None else range(1, n + 1)),
        track_fb=list(fb if fb is not None else [np.full(64, 0.1, np.float32)] * n),
        image_size=size)


def test_no_tracks_features_finite_and_specified():
    x = features(fs(12, 10), FeatureState())
    assert x.shape == (13,) and x.dtype == np.float64 and np.isfinite(x).all()
    assert x[0] == 11 and x[1] == 0 and x[2] == 0
    assert list(x[3:6]) == [0, 0, 0] and x[6] == 1.0
    assert list(x[7:]) == [0, 0, 0, 0, 0, 0]


def test_tracks_but_none_present_at_last_call():
    f = FeatureState()
    features(fs(2, 0), f)                                   # call seen: no tracks
    x = features(fs(3, 1, [[0, 0, 10, 20]]), f)
    assert np.isfinite(x).all() and x[1] == 1 and x[2] == 1 and x[12] == 0


def test_call_detected_by_frames_since_call_zero():
    f = FeatureState()
    box = [100, 100, 150, 200]
    features(fs(2, 0, [box, [300, 100, 350, 200]], ids=[1, 2]), f)   # call just happened
    x = features(fs(3, 1, [[110, 100, 160, 200]], ids=[1]), f)       # track 2 lost, 1 moved 10px
    assert x[1] == 1 and x[2] == -1                                   # n at call was 2
    assert x[12] == pytest.approx(10 / 100)                           # 10 px / box height 100
    # a new call resets the reference
    features(fs(4, 0, [[110, 100, 160, 200]], ids=[1]), f)
    x = features(fs(5, 1, [[110, 100, 160, 200], [0, 0, 5, 5]], ids=[1, 7]), f)
    assert x[2] == 1 and x[12] == 0


def test_consecutive_calls_use_second_snapshot():
    f = FeatureState()
    features(fs(2, 0, [[0, 0, 10, 100], [200, 0, 210, 100]], ids=[1, 2]), f)
    features(fs(3, 0, [[50, 0, 60, 100]], ids=[1]), f)          # second call: only track 1, moved
    x = features(fs(4, 1, [[55, 0, 65, 100], [200, 0, 210, 100]], ids=[1, 2]), f)
    assert x[2] == 1                                             # n at second call was 1, not 2
    assert x[12] == pytest.approx(5 / 100)                       # only track 1, vs frame-3 centre


def test_feature_values():
    boxes = [[0, 0, 10, 20], [5, 0, 15, 20], [100, 0, 110, 40]]
    fb = [np.array([1.0, 3.0, 5.0], np.float32), np.array([2.0], np.float32),
          np.array([4.0, 4.0], np.float32)]
    f = FeatureState()
    features(fs(2, 0, boxes, ids=[1, 2, 3], fb=fb, confs=[0.2, 0.9, 0.5]), f)
    x = features(fs(10, 8, boxes, ids=[1, 2, 3], fb=fb, confs=[0.2, 0.9, 0.5]), f)
    assert x[0] == 9 and x[1] == 3 and x[2] == 0
    assert x[3] == pytest.approx(0.2) and x[4] == pytest.approx(1.6 / 3)
    assert x[5] == pytest.approx(np.percentile([0.2, 0.9, 0.5], 10))
    assert x[6] == pytest.approx(2 / 3)                    # 0.2 and 0.5 are < 0.8118
    assert x[7] == 3.0 and x[8] == 4.0                     # medians 3, 2, 4
    assert x[9] == pytest.approx(5 * 20 / (2 * 200 - 5 * 20))   # boxes 1,2 overlap
    assert x[10] == 1                                      # IoU 1/3 > 0.3
    assert x[11] == pytest.approx(np.mean([20, 20, 40]) / 500)


def test_nonfinite_fb_and_empty_fb_stay_finite():
    fb = [np.full(64, np.inf, np.float32), np.zeros(0, np.float32)]
    x = features(fs(12, 11, [[0, 0, 1, 1], [50, 50, 70, 90]], fb=fb), FeatureState())
    assert np.isfinite(x).all()


def test_signature_only_framestate_and_state():
    assert list(inspect.signature(features).parameters) == ["st", "fstate"]
    assert "gt" not in inspect.getsource(features).lower()


def test_box_error():
    g = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], np.float32)
    assert box_error(g, np.zeros((0, 4), np.float32)) == 1.0
    assert box_error(np.zeros((0, 4), np.float32), g) == 0.0
    assert box_error(np.zeros((0, 4), np.float32), np.zeros((0, 4), np.float32)) == 0.0
    assert box_error(g, g) == 0.0
    # one GT matched exactly, the other missed: 1 - mean(1, 0)
    assert box_error(g, g[:1]) == pytest.approx(0.5)


def test_load_gt_xyxy_by_frame(tmp_path):
    (tmp_path / "gt").mkdir()
    (tmp_path / "gt" / "gt.txt").write_text("1,1,10,20,30,40,1,1,1\n1,2,0,0,5,5,1,1,1\n3,1,1,2,3,4,1,1,1\n")
    g = load_gt(tmp_path)
    assert sorted(g) == [1, 3]
    np.testing.assert_allclose(g[1], [[10, 20, 40, 60], [0, 0, 5, 5]])
    assert g[1].dtype == np.float32


def test_features_run_without_gt(make_dataset, tmp_path):
    import shutil
    name = make_dataset(tmp_path, n_seq=1, n_frames=30)[0]
    shutil.rmtree(tmp_path / name / "gt")
    from sdb.track import run_sequence, stride_schedule
    files = sorted((tmp_path / name / "img1").glob("*.jpg"))
    dets = dict(np.load(tmp_path / f"{name}.npz"))
    f, base, out = FeatureState(), stride_schedule(12), []
    run_sequence(files, dets, lambda st: (out.append(features(st, f)), base(st))[1])
    assert len(out) == 29 and np.isfinite(np.array(out)).all()


def test_log_rows_gaps_labels_and_no_calls(make_dataset, tmp_path):
    from sdb.policy_log import log_sequence
    name = make_dataset(tmp_path, n_seq=1, n_frames=40)[0]
    X, y, gap = log_sequence(tmp_path / name, dict(np.load(tmp_path / f"{name}.npz")), 12, 9, 16,
                             signal=None)
    # calls at 1, 13, 25, 37; non-call frames t with since+1 = gap
    assert X.shape == (len(y), 13) and len(gap) == len(y)
    assert gap.min() >= 9 and gap.max() <= 12                    # stride 12: since+1 <= 11
    expect = [t - c for c in (1, 13, 25) for t in range(c + 1, c + 12) if t - c >= 9]
    assert sorted(gap.tolist()) == sorted(expect)
    assert np.isfinite(X).all() and np.isfinite(y).all()
    assert ((y >= 0) & (y <= 1)).all()
    np.testing.assert_array_equal(X[:, 0], gap)                  # feature 1 == since + 1


def test_cli_writes_npz_and_meta(make_dataset, tmp_path):
    from sdb import policy_log
    data = tmp_path / "data"
    data.mkdir()
    name = make_dataset(data, n_seq=1, n_frames=40)[0]
    out = tmp_path / "rows.npz"
    rc = policy_log.main(["--data", str(data), "--dets", str(data), "--seqs", name,
                          "--strides", "12", "--out", str(out), "--workers", "1",
                          "--no-signal"])
    assert rc == 0
    z = np.load(out)
    assert set(z.files) == {"X", "y", "seq", "stride", "gap"}
    assert z["X"].shape[1] == 13 and len(z["y"]) == len(z["seq"]) == len(z["stride"]) == len(z["gap"])
    assert set(z["seq"]) == {name} and set(z["stride"]) == {12}
    meta = json.loads((tmp_path / "rows.npz.meta.json").read_text())
    assert {"argv", "git_commit", "dets_sha256"} <= set(meta)
