import numpy as np
import pytest

from sdb import gain_log

K = 16


def _synth(n, per_frame=0.1):
    """Per-phase series at frames t = 2..n: error resets to 0 at a call frame's successor
    and grows by per_frame per frame without a call; pre-call view e_t = per_frame * gap."""
    series = {}
    for p in range(K):
        calls = [1] + [t for t in range(2, n + 1) if (t - 1) % K == p]
        e, call, gap, X = [], [], [], []
        for t in range(2, n + 1):
            last = max(c for c in calls if c < t)
            g = t - last
            e.append(per_frame * g)
            call.append(int((t - 1) % K == p))
            gap.append(g)
            X.append(np.full(13, float(t)))
        series[p] = (np.array(e), np.array(call), np.array(gap), np.array(X))
    return series


def test_label_sign_and_hand_value():
    n = 60
    X, y, gap, phase, frame = gain_log.build_rows(_synth(n), n, return_frame=True)
    # row (p=0, t=10): gap 9 (call at 1); p* = 9 (calls at t=10).
    i = [k for k in range(len(y)) if phase[k] == 0 and frame[k] == 10]
    assert len(i) == 1 and gap[i[0]] == 9
    # p: gaps at 11..14 = 10,11,12,13 -> mean 11.5 * 0.1 ; p*: gaps 1..4 -> mean 2.5 * 0.1
    assert y[i[0]] == pytest.approx(0.1 * 11.5 - 0.1 * 2.5)
    assert (y > 0).all()
    assert (X[:, 0] == frame).all()


def test_exact_row_set_60_frames():
    n = 60
    X, y, gap, phase, frame = gain_log.build_rows(_synth(n), n, return_frame=True)
    want = set()
    for p in range(K):
        calls = {1} | {t for t in range(2, n + 1) if (t - 1) % K == p}
        for t in range(2, n + 1):
            if t in calls or t + 4 > n:
                continue
            last = max(c for c in calls if c < t)
            if 9 <= t - last <= 11 and not any(s in calls for s in range(t + 1, t + 5)):
                want.add((p, t))
    got = set(zip(phase.tolist(), frame.tolist()))
    assert len(got) == len(y) and got == want and len(want) > 0
    assert gap.min() >= 9 and gap.max() <= 11
    # no row at a frame p calls
    assert all((t - 1) % K != p and t != 1 for p, t in got)


def test_e_series_matches_policy_log_label(make_dataset, tmp_path):
    from sdb.policy_log import log_sequence
    from sdb.track import stride_schedule
    name = make_dataset(tmp_path, n_seq=1, n_frames=40)[0]
    dets = dict(np.load(tmp_path / f"{name}.npz"))
    for p in (0, 5):
        e, call, g, X = gain_log.log_phase(tmp_path / name, dets, p, signal=None)
        Xp, yp, gp, icp = log_sequence(tmp_path / name, dets, 0, 1, 16, signal=None,
                                       schedule=stride_schedule(16, p))
        np.testing.assert_array_equal(e, yp)
        np.testing.assert_array_equal(g, gp)
        np.testing.assert_array_equal(X, Xp)
        np.testing.assert_array_equal(call, icp)


def test_workers_below_one_rejected(tmp_path):
    with pytest.raises(SystemExit):
        gain_log.main(["--data", str(tmp_path), "--dets", str(tmp_path), "--seqs",
                       "dancetrack0001", "--out", str(tmp_path / "g.npz"), "--workers", "0"])


def test_rejects_dev_sequence_before_any_job(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("job ran")
    monkeypatch.setattr(gain_log, "_job", boom)
    with pytest.raises(ValueError, match="training sequences"):
        gain_log.main(["--data", str(tmp_path), "--dets", str(tmp_path), "--seqs",
                       "dancetrack0012", "--out", str(tmp_path / "g.npz"), "--inline"])


def test_deterministic_and_cli_columns(make_dataset, tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    name = make_dataset(data, n_seq=1, n_frames=60)[0]
    outs = []
    for k in "ab":
        out = tmp_path / f"g_{k}.npz"
        rc = gain_log.main(["--data", str(data), "--dets", str(data), "--seqs", name,
                            "--out", str(out), "--no-signal", "--allow-any-seq", "--inline"])
        assert rc == 0
        outs.append(np.load(out))
    a, b = outs
    assert set(a.files) == {"X", "y", "seq", "stride", "gap", "is_call", "phase"}
    for k in a.files:
        np.testing.assert_array_equal(a[k], b[k])
    assert len(a["y"]) > 0 and set(a["stride"]) == {16} and (a["is_call"] == 0).all()
    assert set(a["gap"]) <= {9, 10, 11} and np.isfinite(a["X"]).all() and np.isfinite(a["y"]).all()
    assert (tmp_path / "g_a.npz.meta.json").exists()
