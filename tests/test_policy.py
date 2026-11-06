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
    X, y, gap, ic = log_sequence(tmp_path / name, dict(np.load(tmp_path / f"{name}.npz")), 12, 9, 16,
                             signal=None)
    # calls at 1, 13, 25, 37; every consulted frame t with since+1 = gap, call frames included
    assert X.shape == (len(y), 13) and len(gap) == len(y)
    assert gap.min() >= 9 and gap.max() <= 12
    assert sorted(gap[ic == 1].tolist()) == [12, 12, 12]          # calls at 13, 25, 37
    expect = [t - c for c in (1, 13, 25) for t in range(c + 1, c + 13) if t - c >= 9]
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
                          "--no-signal", "--allow-any-seq"])
    assert rc == 0
    z = np.load(out)
    assert set(z.files) == {"X", "y", "seq", "stride", "gap", "is_call"}
    assert z["X"].shape[1] == 13 and len(z["y"]) == len(z["seq"]) == len(z["stride"]) == len(z["gap"])
    assert set(z["seq"]) == {name} and set(z["stride"]) == {12}
    meta = json.loads((tmp_path / "rows.npz.meta.json").read_text())
    assert {"argv", "git_commit", "dets_sha256"} <= set(meta)


# ---- Task 2: PolicyTrigger and training ----
class _Stub:
    def __init__(self, v):
        self.v, self.seen = v, []

    def predict(self, X):
        self.seen.append(np.array(X, copy=True))
        return np.full(len(X), self.v)


def _drive(trig, n, confs=(0.9,), boxes=((0, 0, 10, 20),), ntr=None):
    calls, since = [], 0   # since = frames_since_call as run_sequence reports it
    for t in range(2, n + 1):
        if ntr is not None:
            confs, boxes = (0.9,) * ntr(t), tuple((20 * k, 0, 20 * k + 10, 20) for k in range(ntr(t)))
        st = FrameState(frame=t, n_frames=n, frames_since_call=since,
                        track_confs=list(confs), track_boxes=np.array(boxes, np.float32),
                        track_ids=np.arange(len(confs)), track_fb=[np.zeros(3)] * len(confs),
                        image_size=(100, 100))
        if trig(st):
            calls.append(t)
            since = 0
        else:
            since += 1
    return calls


@pytest.mark.parametrize("n", [40, 97, 300])
def test_policy_trigger_always_high_respects_cap_and_min_gap(n):
    from sdb.policy import PolicyTrigger
    stub = _Stub(1.0)
    trig = PolicyTrigger(stub, theta=0.5, W=96, A=8, B=2, min_gap=9, max_gap=16, budget=12)
    calls = _drive(trig, n)
    assert len(calls) <= 1 + (n - 1) // 12
    full = [1] + calls
    gaps = np.diff(full)
    # a gap < 9 is only allowed where the catch-up condition holds (frames_left <= left * min_gap)
    prev = 1
    for c in calls:
        if c - prev < 9:
            w = (c - 2) // 96
            start, r = 2 + w * 96, min(96, n - 1 - w * 96)
            allowance = 8 if r >= 96 else r // 12
            used = sum(1 for x in calls if start <= x < c)
            assert start + r - c <= (allowance - used) * 9, (c, prev)
        prev = c
    assert len(stub.seen) > 0


def test_policy_trigger_never_calls_model_below_min_gap_but_syncs_features():
    from sdb.policy import PolicyTrigger
    stub = _Stub(0.0)   # never above theta: only max_gap / catch-up calls
    trig = PolicyTrigger(stub, theta=0.5, W=96, A=8, B=2, min_gap=9, max_gap=16, budget=12)
    calls = _drive(trig, 100)
    assert calls and all(b - a <= 16 for a, b in zip([1] + calls, calls))
    assert all(x[0, 0] >= 9 for x in stub.seen)


def test_policy_trigger_features_every_frame_and_snapshot_after_forced_call(monkeypatch):
    from sdb import policy
    from sdb.policy import PolicyTrigger
    spy = []
    real = policy.features
    stub = _Stub(0.0)   # model never fires: first call is the max_gap call at frame 17
    trig = PolicyTrigger(stub, theta=0.5, W=96, A=8, B=2, min_gap=9, max_gap=16, budget=12)
    xs = {}
    orig = real

    def rec(st, fs):
        x = orig(st, fs)
        xs[st.frame] = x
        return x
    monkeypatch.setattr(policy, "features", lambda st, fs: (spy.append(st.frame), rec(st, fs))[1])
    calls = _drive(trig, 200, ntr=lambda t: 1 if t <= 10 else 3)
    assert spy == list(range(2, 201))                 # every consulted frame, in order
    assert calls[0] == 17
    assert xs[16][2] == 2                            # 3 tracks now, snapshot at frame 2 had 1
    assert xs[19][2] == 0 and xs[19][0] == 2         # snapshot refreshed at frame 18 (3 tracks)


def test_policy_trigger_compares_prediction_to_theta():
    from sdb.policy import PolicyTrigger
    hi = _drive(PolicyTrigger(_Stub(0.6), 0.5, 96, 8, 2, 9, 16, 12), 60)
    lo = _drive(PolicyTrigger(_Stub(0.4), 0.5, 96, 8, 2, 9, 16, 12), 60)
    assert hi[0] == 10 and lo[0] > 10   # frame 10: gap 9


def test_load_model_checks_sha(tmp_path):
    import joblib
    from sdb.policy import load_model
    p = tmp_path / "m.joblib"
    joblib.dump({"a": 1}, p)
    import hashlib
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    assert load_model(p, sha) == {"a": 1}
    with pytest.raises(ValueError, match="sha256"):
        load_model(p, "0" * 64)


TRAIN_SEQS = ["dancetrack0001", "dancetrack0002", "dancetrack0015", "dancetrack0016",
              "dancetrack0020", "dancetrack0023"]


def _synthetic(n_seq=6, per=80, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_seq * per, 13))
    X[:, 0] = rng.integers(9, 17, size=len(X))
    y = np.clip(0.05 * X[:, 0] + 0.2 * X[:, 3] + 0.05 * rng.normal(size=len(X)), 0, 1)
    seq = np.repeat(TRAIN_SEQS[:n_seq], per)
    stride = np.tile([12, 16], len(X) // 2)
    gap = np.where(stride == 12, 12, X[:, 0].astype(int))
    return dict(X=X, y=y, seq=seq, stride=stride, gap=gap)


def test_train_is_deterministic_and_reports(tmp_path):
    from sdb.policy_train import train
    rows = _synthetic()
    m1, r1 = train(**rows)
    m2, r2 = train(**rows)
    np.testing.assert_array_equal(m1.predict(rows["X"]), m2.predict(rows["X"]))
    assert r1["theta"] == r2["theta"] and r1["cv_spearman_model"] == r2["cv_spearman_model"]
    sel = (rows["stride"] == 12) & (rows["gap"] == 12)
    assert r1["theta"] == float(np.median(m1.predict(rows["X"][sel])))
    assert r1["stop"] == (r1["cv_spearman_model"] < r1["cv_spearman_feature1"] + 0.05)
    assert r1["cv_folds"] == 5 and r1["n_rows"] == len(rows["y"])


def test_train_fails_clearly_with_fewer_than_5_sequences():
    from sdb.policy_train import train
    with pytest.raises(ValueError, match="at least 5"):
        train(**_synthetic(n_seq=3))


def test_train_cli_no_cv_writes_model_and_report(tmp_path):
    from sdb import policy_train
    rows = _synthetic(n_seq=1)
    np.savez(tmp_path / "r.npz", **rows)
    rc = policy_train.main(["--rows", str(tmp_path / "r.npz"), "--out-model", str(tmp_path / "m.joblib"),
                            "--report", str(tmp_path / "rep.json"), "--no-cv"])
    assert rc == 0
    rep = json.loads((tmp_path / "rep.json").read_text())
    import hashlib
    assert rep["model_sha256"] == hashlib.sha256((tmp_path / "m.joblib").read_bytes()).hexdigest()
    assert rep["cv_skipped"] is True and "theta" in rep and "theta_basis" in rep


def test_train_theta_gap_empty_is_a_clear_error_and_option_works():
    from sdb.policy_train import train
    rows = _synthetic()
    rows["gap"] = np.minimum(rows["gap"], 11)
    with pytest.raises(ValueError, match="gap 12"):
        train(**rows, cv=False)
    _, rep = train(**rows, cv=False, theta_gap=11)
    assert rep["theta_gap"] == 11
    assert rep["model_params"]["early_stopping"] is False


def test_stride12_gap12_rows_exist_and_are_calls(make_dataset, tmp_path):
    from sdb.policy_log import log_sequence
    name = make_dataset(tmp_path, n_seq=1, n_frames=40)[0]
    X, y, gap, ic = log_sequence(tmp_path / name, dict(np.load(tmp_path / f"{name}.npz")), 12, 9, 16)
    sel = gap == 12
    assert sel.sum() == 3 and (ic[sel] == 1).all() and (ic[~sel] == 0).all()
    from sdb.policy_train import make_model
    assert make_model().get_params()["early_stopping"] is False


def test_train_rejects_dev_sequences():
    from sdb.policy_train import train
    rows = _synthetic()
    rows["seq"] = np.where(rows["seq"] == "dancetrack0001", "dancetrack0012", rows["seq"])
    with pytest.raises(ValueError, match="training sequences"):
        train(**rows, cv=False)


def test_policy_log_rejects_dev_sequences(tmp_path):
    from sdb import policy_log
    with pytest.raises(ValueError, match="training sequences"):
        policy_log.main(["--data", str(tmp_path), "--dets", str(tmp_path), "--seqs",
                         "dancetrack0012", "--out", str(tmp_path / "r.npz")])


class _Seq:
    """Stub model returning the given values in turn (one per predict call)."""
    def __init__(self, vals):
        self.vals, self.i = list(vals), 0

    def predict(self, X):
        v = self.vals[min(self.i, len(self.vals) - 1)]
        self.i += 1
        return np.full(len(X), v)


def test_policy_trigger_running_quantile_threshold():
    from sdb.policy import PolicyTrigger
    # warm-up 3: first 3 consulted predictions are judged against fixed theta 0.5;
    # from the 4th, against the 0.5-quantile of all predictions so far (incl. current).
    t = PolicyTrigger(_Seq([0.9, 0.9, 0.9, 0.95]), 0.5, 96, 8, 2, 9, 16, 12,
                      theta_quantile=0.5, theta_warmup=3)
    st = FrameState(frame=10, n_frames=100, frames_since_call=8, image_size=(100, 100))
    t._x = np.zeros(13)
    assert [t._rule(st) for _ in range(3)] == [True, True, True]   # 0.9 >= 0.5
    assert t._rule(st) is True                                    # 0.95 >= median(.9,.9,.9,.95)
    t2 = PolicyTrigger(_Seq([0.9, 0.9, 0.9, 0.6]), 0.5, 96, 8, 2, 9, 16, 12,
                       theta_quantile=0.5, theta_warmup=3)
    t2._x = np.zeros(13)
    assert [t2._rule(st) for _ in range(4)] == [True, True, True, False]  # 0.6 < 0.9


def test_policy_trigger_quantile_history_resets_per_sequence():
    from sdb.policy import PolicyTrigger
    t = PolicyTrigger(_Stub(0.9), 0.5, 96, 8, 2, 9, 16, 12, theta_quantile=0.5, theta_warmup=3)
    _drive(t, 60)
    n1 = len(t._preds)
    assert n1 > 0
    _drive(t, 12)        # a new sequence starts at frame 2: history cleared
    assert len(t._preds) < n1


def test_log_sequence_under_a_given_schedule(make_dataset, tmp_path):
    from sdb.policy_log import log_sequence
    from sdb.track import stride_schedule
    name = make_dataset(tmp_path, n_seq=1, n_frames=40)[0]
    dets = dict(np.load(tmp_path / f"{name}.npz"))
    a = log_sequence(tmp_path / name, dets, 12, 9, 16, signal=None)
    b = log_sequence(tmp_path / name, dets, 0, 9, 16, signal=None, schedule=stride_schedule(12, 0))
    for u, v in zip(a, b):
        np.testing.assert_array_equal(u, v)


def test_cli_policy_config_logs_stride_zero(make_dataset, tmp_path, monkeypatch):
    from sdb import policy_log
    from sdb.track import stride_schedule
    data = tmp_path / "data"
    data.mkdir()
    name = make_dataset(data, n_seq=1, n_frames=40)[0]
    cfg = tmp_path / "p.json"
    cfg.write_text("{}")
    # the worker builds the schedule from the config; stub that builder (no model file needed)
    monkeypatch.setattr(policy_log, "_policy_schedule", lambda path: stride_schedule(12, 0))
    out = tmp_path / "rows.npz"
    rc = policy_log.main(["--data", str(data), "--dets", str(data), "--seqs", name,
                          "--policy-config", str(cfg), "--out", str(out), "--workers", "1",
                          "--no-signal", "--allow-any-seq", "--inline"])
    assert rc == 0
    z = np.load(out)
    assert set(z["stride"]) == {0} and len(z["y"]) > 0


def test_train_cli_accepts_several_rows_files(tmp_path):
    from sdb import policy_train
    rng = np.random.default_rng(0)
    paths = []
    for k in range(2):
        n = 300
        seq = np.array(sorted(policy_train.TRAIN_SEQS))[rng.integers(0, 15, n)]
        X = rng.random((n, 13))
        X[:, 0] = rng.integers(9, 17, n)
        p = tmp_path / f"r{k}.npz"
        np.savez(p, X=X, y=X[:, 1], seq=seq.astype(str), stride=np.full(n, 12 if k == 0 else 0),
                 gap=X[:, 0].astype(np.int64), is_call=np.zeros(n, np.int64))
        paths.append(str(p))
    rep = tmp_path / "rep.json"
    rc = policy_train.main(["--rows", *paths, "--out-model", str(tmp_path / "m.joblib"),
                            "--report", str(rep)])
    assert rc == 0
    r = json.loads(rep.read_text())
    assert r["n_rows"] == 600 and len(r["rows_sha256"]) == 2


def test_train_theta_all_uses_every_row():
    from sdb.policy_train import train
    rows = _synthetic()
    rows["stride"] = np.full(len(rows["y"]), 16)       # no stride-12 rows at all
    rows["gap"] = np.minimum(rows["gap"], 11)
    with pytest.raises(ValueError):
        train(**rows, cv=False)
    m, rep = train(**rows, cv=False, theta_all=True)
    assert rep["theta"] == float(np.median(m.predict(rows["X"])))
    assert rep["n_theta_rows"] == len(rows["y"]) and "all rows" in rep["theta_basis"]


def test_train_cli_theta_all(tmp_path):
    from sdb import policy_train
    rows = _synthetic(n_seq=1)
    rows["stride"] = np.full(len(rows["y"]), 16)
    np.savez(tmp_path / "r.npz", **rows)
    rc = policy_train.main(["--rows", str(tmp_path / "r.npz"), "--out-model", str(tmp_path / "m.joblib"),
                            "--report", str(tmp_path / "rep.json"), "--no-cv", "--theta-all"])
    assert rc == 0
    rep = json.loads((tmp_path / "rep.json").read_text())
    assert rep["n_theta_rows"] == len(rows["y"]) and "all rows" in rep["theta_basis"]


def test_report_key_order_default_path():
    from sdb.policy_train import train
    _, rep = train(**_synthetic(), cv=False)
    keys = list(rep)
    i = keys.index("theta")
    assert keys[i:i + 4] == ["theta", "theta_gap", "theta_basis", "n_theta_rows"]
    _, rep = train(**_synthetic(), cv=False, theta_all=True)
    keys = list(rep)
    assert keys[keys.index("theta"):][:4] == ["theta", "theta_gap", "theta_basis", "n_theta_rows"]
