import hashlib
import json
from math import floor
from pathlib import Path

import numpy as np
import pytest

from sdb.track import FrameState
from sdb.trigger import (BudgetedTrigger, config_sha256, load_trigger, parse_trigger_config,
                         parse_trigger_config_rule, split_trigger_params)

ROOT = Path(__file__).resolve().parents[1]


def run(trig, n, confs):
    for t in range(2, n + 1):
        trig(FrameState(frame=t, frames_since_call=1, track_confs=list(confs)))
    return trig.calls


@pytest.mark.parametrize("n", [10, 17, 1203])
def test_cap_always_true(n):
    t = BudgetedTrigger(0.5, 0.25, 4, 16)
    assert 1 + run(t, n, [0.1, 0.1]) == 1 + floor((n - 1) / 16)


def test_never_trigger_uses_budget():
    # Rule never fires; the c_max=4 safety valve fires first at credit 4
    # (frame 65), then every 16 frames. Credit is not lost: up to c_max - 1 calls
    # stay in reserve at sequence end, so this is floor((1202 - 3*16)/16) = 72,
    # below the cap of 75 (see report).
    t = BudgetedTrigger(0.5, 0.25, 4, 16)
    assert run(t, 1203, [1.0, 1.0]) == 72
    assert run(BudgetedTrigger(0.5, 0.25, 4, 16), 1203, [1.0]) <= floor(1202 / 16)


def test_no_tracks_fires_when_credit():
    t = BudgetedTrigger(0.5, 0.25, 4, 16)
    fired = [f for f in range(2, 40)
             if t(FrameState(frame=f, frames_since_call=1, track_confs=[]))]
    assert fired[0] == 17


def test_threshold_strict():
    t = BudgetedTrigger(0.5, 0.25, 1e9, 16)
    assert run(t, 200, [0.5, 0.5]) == 0


def _phi(phi):
    t = BudgetedTrigger(0.5, phi, 1e9, 16)
    return run(t, 17, [0.1, 0.9, 0.9, 0.9])


def test_phi():
    assert _phi(0.25) == 1
    assert _phi(0.3) == 0


def test_load_trigger(tmp_path):
    p = tmp_path / "c.json"
    base = {"rule": "frac_low_conf", "tau": 0.4, "phi": 0.25, "c_max": 4, "budget": 16}
    p.write_text(json.dumps(base))
    t = load_trigger(p)
    assert t.tau == 0.4 and t.calls == 0
    assert len(config_sha256(p)) == 64
    for bad in ({**base, "tau": None}, {**base, "rule": "x"},
                {k: v for k, v in base.items() if k != "tau"}):
        p.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            load_trigger(p)


def test_load_trigger_budget_and_keys(tmp_path):
    p = tmp_path / "c.json"
    base = {"rule": "frac_low_conf", "tau": 0.4, "phi": 0.25, "c_max": 4, "budget": 16}
    for bad in ({**base, "budget": 8}, {k: v for k, v in base.items() if k != "budget"},
                {**base, "extra": 1}):
        p.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            load_trigger(p)


def test_parse_trigger_config_sha_of_parsed_bytes(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"rule": "frac_low_conf", "tau": 0.4, "phi": 0.25,
                             "c_max": 4, "budget": 16}))
    params, sha = parse_trigger_config(p)
    assert params == {"tau": 0.4, "phi": 0.25, "c_max": 4, "budget": 16, "min_gap": 0}
    assert sha == config_sha256(p)



def _st(frame, since, confs):
    return FrameState(frame=frame, frames_since_call=since, track_confs=list(confs))


def test_min_gap_blocks_rule_only():
    # gap = frames_since_call + 1. Rule fires only when gap >= min_gap.
    t = BudgetedTrigger(tau=0.5, phi=0.25, c_max=4, min_gap=8)
    t.credit = 1.0
    assert not t(_st(20, 6, [0.1]))   # gap 7 < 8: rule blocked (credit 1.0625 < c_max)
    assert t(_st(21, 7, [0.1]))       # gap 8: rule allowed
    assert t.calls == 1


def test_min_gap_does_not_block_full_credit():
    t = BudgetedTrigger(tau=0.5, phi=0.25, c_max=2, min_gap=8)
    t.credit = 1.95
    assert t(_st(30, 0, [1.0]))       # credit 2.0125 >= c_max fires even at gap 1


def test_min_gap_default_zero_keeps_old_behaviour():
    a = BudgetedTrigger(tau=0.5, phi=0.25, c_max=2)
    b = BudgetedTrigger(tau=0.5, phi=0.25, c_max=2, min_gap=0)
    seq = [(t, (t * 7) % 5, [0.1 if t % 3 else 0.9]) for t in range(2, 400)]
    assert [a(_st(*x)) for x in seq] == [b(_st(*x)) for x in seq]


def test_config_min_gap_optional(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"rule": "frac_low_conf", "tau": 0.5, "phi": 0.25,
                             "c_max": 2, "budget": 16, "min_gap": 8}))
    assert load_trigger(p).min_gap == 8
    p.write_text(json.dumps({"rule": "frac_low_conf", "tau": 0.5, "phi": 0.25,
                             "c_max": 2, "budget": 16}))
    assert load_trigger(p).min_gap == 0


D2 = {"rule": "frac_low_conf_app_unc", "tau": 0.5, "phi": 0.25, "c_max": 4, "budget": 16,
      "min_gap": 0, "embed_model": "resnet18_imagenet1k_v1", "embed_device": "cpu"}


def test_parse_d2_config(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(D2))
    params, sha = parse_trigger_config(p)
    assert params == {"tau": 0.5, "phi": 0.25, "c_max": 4, "budget": 16, "min_gap": 0,
                      "embed_model": "resnet18_imagenet1k_v1", "embed_device": "cpu"}
    assert sha == hashlib.sha256(p.read_bytes()).hexdigest()
    t = load_trigger(p)
    assert isinstance(t, BudgetedTrigger) and t.tau == 0.5
    kw, emb = split_trigger_params(params)
    assert set(kw) == {"tau", "phi", "c_max", "budget", "min_gap"}
    assert emb == {"embed_model": "resnet18_imagenet1k_v1", "embed_device": "cpu"}
    assert split_trigger_params({"tau": 1, "phi": 1, "c_max": 1, "budget": 16,
                                 "min_gap": 0})[1] is None
    for bad in ({**D2, "embed_model": "resnet50"}, {**D2, "tau": None},
                {**D2, "embed_device": "tpu"},
                {k: v for k, v in D2.items() if k != "embed_model"},
                {**D2, "rule": "frac_low_conf"}):
        p.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            parse_trigger_config(p)


def test_trigger_cap_kalman(tmp_path, make_dataset):
    from sdb.appearance import AppUncSignal, Embedder
    from sdb.kalman import run_sequence_kf
    seqs = make_dataset(tmp_path)
    emb = Embedder(device="cpu")
    for s in seqs:
        files = sorted((tmp_path / s / "img1").glob("*.jpg"))
        dets = dict(np.load(tmp_path / f"{s}.npz"))
        trig = BudgetedTrigger(tau=1.01, phi=0.25, c_max=4, budget=16)
        _, n_calls = run_sequence_kf(files, dets, trig, signal=AppUncSignal(emb))
        assert n_calls == 1 + floor((40 - 1) / 16)


D3 = {**D2, "rule": "frac_low_conf_app"}


def test_parse_d3_config(tmp_path):
    from sdb.trigger import parse_trigger_config_rule
    p = tmp_path / "c.json"
    p.write_text(json.dumps(D3))
    params, sha, rule = parse_trigger_config_rule(p)
    assert rule == "frac_low_conf_app" and params == parse_trigger_config(p)[0]
    assert params["embed_device"] == "cpu" and params["budget"] == 16
    assert split_trigger_params(params)[1]["embed_model"] == "resnet18_imagenet1k_v1"
    assert sha == hashlib.sha256(p.read_bytes()).hexdigest()
    for bad in ({**D3, "extra": 1}, {**D3, "tau": None}, {**D3, "budget": 8},
                {**D3, "embed_model": "resnet50"}, {**D3, "embed_device": "tpu"},
                {k: v for k, v in D3.items() if k != "embed_device"}):
        p.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            parse_trigger_config(p)
    p.write_text(json.dumps({**D3, "tau": None}))
    assert parse_trigger_config(p, allow_null_tau=True)[0]["tau"] is None
    # D1 and D2 parse as before
    p.write_text(json.dumps(D2))
    assert parse_trigger_config_rule(p)[2] == "frac_low_conf_app_unc"
    p.write_text(json.dumps({"rule": "frac_low_conf", "tau": 0.4, "phi": 0.25,
                             "c_max": 4, "budget": 16}))
    assert parse_trigger_config_rule(p)[2] == "frac_low_conf"
    assert "embed_model" not in parse_trigger_config(p)[0]


def _lk_cap(tmp_path, files, dets):
    from sdb.appearance import AppSignal, Embedder
    from sdb.track import run_sequence
    trig = BudgetedTrigger(tau=1.01, phi=0.25, c_max=4, budget=16)
    _, n_calls = run_sequence(files, dets, trig, signal=AppSignal(Embedder(device="cpu")))
    return n_calls


def test_trigger_cap_lk_app(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path)
    for s in seqs:
        files = sorted((tmp_path / s / "img1").glob("*.jpg"))
        dets = dict(np.load(tmp_path / f"{s}.npz"))
        assert _lk_cap(tmp_path, files, dets) == 1 + floor((40 - 1) / 16)
        keep = ~((dets["frame"] >= 10) & (dets["frame"] <= 30))   # no detections 10-30
        dets2 = {**dets, "boxes": dets["boxes"][keep], "scores": dets["scores"][keep],
                 "frame": dets["frame"][keep]}
        assert _lk_cap(tmp_path, files, dets2) <= 1 + floor((40 - 1) / 16)


# ---- D4 WindowedTrigger ----
from sdb.trigger import WindowedTrigger  # noqa: E402

D4 = {"rule": "windowed_app", "tau": 0.5, "phi": 0.25, "budget": 16, "W": 128, "A": 8,
      "B": 2, "min_gap": 8, "max_gap": 32, "embed_model": "resnet18_imagenet1k_v1",
      "embed_device": "cpu"}
LENGTHS = [2, 17, 129, 130, 145, 257, 604, 883, 1203]


def sim(n, confs, trig=None, **kw):
    """Mimic run_sequence's call loop; returns the call frames (frame 1 included)."""
    trig = trig or WindowedTrigger(0.5, 0.25, **kw)
    calls, since = [1], 0
    for t in range(2, n + 1):
        c = confs(t) if callable(confs) else confs
        if trig(FrameState(frame=t, frames_since_call=since, track_confs=list(c), n_frames=n)):
            calls.append(t)
            since = 0
        else:
            since += 1
    assert trig.calls == len(calls) - 1
    return calls


@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("confs", [[1.0, 1.0], []], ids=["never", "always"])
def test_windowed_total_is_cap(n, confs):
    # last window r % 16 == 0, < 16, > 16 are all covered by LENGTHS
    calls = sim(n, confs)
    assert len(calls) == 1 + (n - 1) // 16
    gaps = np.diff(calls)
    if len(gaps):
        # Never firing: the max_gap path calls at gap 32. Always firing: a window's
        # allowance is used up before its end, so the next call can only come in the
        # next window, which allows a gap of up to 33 frames.
        assert gaps.min() >= 8 and gaps.max() <= (32 if confs else 33)


@pytest.mark.parametrize("n", LENGTHS)
def test_windowed_never_fires_gaps(n):
    calls = sim(n, [1.0, 1.0])
    gaps = np.diff(calls)
    assert len(calls) == 1 + (n - 1) // 16
    if n >= 129:
        assert (gaps > 1).all()          # no consecutive-frame bursts
        assert gaps.max() <= 32


@pytest.mark.parametrize("n", [129, 257, 604, 1203])
def test_windowed_always_fires_within_allowance(n):
    t = WindowedTrigger(0.5, 0.25)
    calls = sim(n, [], trig=t)
    for w in range(0, (n - 1 + 127) // 128):
        in_w = [c for c in calls[1:] if 2 + 128 * w <= c < 2 + 128 * (w + 1)]
        assert len(in_w) <= 8
    assert (np.diff(calls) >= 8).all()   # rule path: min_gap holds everywhere


def test_windowed_min_gap_across_boundary():
    # window 0 = frames 2..129; spend the allowance so the last call lands on 129 or so
    t = WindowedTrigger(0.5, 0.25)
    calls = sim(300, [], trig=t)
    # first call of window 1 (frame >= 130) is at least min_gap after the last of window 0
    last0 = max(c for c in calls if c < 130)
    first1 = min(c for c in calls if c >= 130)
    assert first1 - last0 >= 8
    # direct: a call right before the boundary blocks the rule for the next 7 frames
    t2 = WindowedTrigger(0.5, 0.25)
    n = 400
    # at frame 130 (window 1, e=1), since=0 (call on 129): rule blocked
    assert not t2(FrameState(frame=130, frames_since_call=0, track_confs=[], n_frames=n))
    assert not t2(FrameState(frame=137, frames_since_call=6, track_confs=[], n_frames=n))  # gap 7
    assert t2(FrameState(frame=138, frames_since_call=7, track_confs=[], n_frames=n))      # gap 8


@pytest.mark.parametrize("kw", [{}, {"n_frames": 0}])
def test_windowed_requires_n_frames(kw):
    t = WindowedTrigger(0.5, 0.25)
    with pytest.raises(ValueError, match="n_frames"):
        t(FrameState(frame=5, frames_since_call=1, track_confs=[], **kw))


def test_windowed_no_more_than_b_ahead():
    # rule always true: used < e // 16 + B caps the early spending; with since large
    n = 400
    t = WindowedTrigger(0.5, 0.25)
    fired = [f for f in range(2, 30)
             if t(FrameState(frame=f, frames_since_call=20, track_confs=[], n_frames=n))]
    assert fired == [2, 3, 17]          # B = 2 ahead; the third waits until e = 16


def test_parse_windowed_config(tmp_path):
    from sdb.trigger import parse_trigger_config_rule
    p = tmp_path / "c.json"
    p.write_text(json.dumps(D4))
    params, sha, rule = parse_trigger_config_rule(p)
    assert rule == "windowed_app" and params == parse_trigger_config(p)[0]
    assert sha == hashlib.sha256(p.read_bytes()).hexdigest()
    kw, emb = split_trigger_params(params)
    assert set(kw) == {"tau", "phi", "W", "A", "B", "min_gap", "max_gap", "budget"}
    assert emb == {"embed_model": "resnet18_imagenet1k_v1", "embed_device": "cpu"}
    assert isinstance(load_trigger(p), WindowedTrigger)
    assert WindowedTrigger(**kw).max_gap == 32
    for bad in ({**D4, "extra": 1}, {**D4, "tau": None}, {**D4, "budget": 8},
                {**D4, "A": 7}, {**D4, "W": 64}, {**D4, "embed_model": "resnet50"},
                {**D4, "embed_device": "tpu"}, {**D4, "c_max": 4},
                {k: v for k, v in D4.items() if k != "max_gap"},
                {**D4, "B": 1.5}):
        p.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            parse_trigger_config(p)
    p.write_text(json.dumps({**D4, "tau": None}))
    assert parse_trigger_config(p, allow_null_tau=True)[0]["tau"] is None
    p.write_text(json.dumps({**D4, "W": 64, "A": 4}))
    assert parse_trigger_config(p)[0]["W"] == 64
    # D1, D2, D3 unchanged
    p.write_text(json.dumps(D3))
    assert parse_trigger_config_rule(p)[2] == "frac_low_conf_app"
    assert split_trigger_params(parse_trigger_config(p)[0])[0].keys() == {
        "tau", "phi", "c_max", "budget", "min_gap"}
    p.write_text(json.dumps(D2))
    assert parse_trigger_config_rule(p)[2] == "frac_low_conf_app_unc"
    p.write_text(json.dumps({"rule": "frac_low_conf", "tau": 0.4, "phi": 0.25,
                             "c_max": 4, "budget": 16}))
    assert isinstance(load_trigger(p), BudgetedTrigger)


def test_windowed_cap_lk_app(tmp_path, make_dataset):
    from sdb.appearance import AppSignal, Embedder
    from sdb.track import run_sequence
    seqs = make_dataset(tmp_path)
    emb = Embedder(device="cpu")
    for s in seqs:
        files = sorted((tmp_path / s / "img1").glob("*.jpg"))
        dets = dict(np.load(tmp_path / f"{s}.npz"))
        for tau in (1.01, -1.0):   # rule always / never true
            trig = WindowedTrigger(tau, 0.25)
            _, n_calls = run_sequence(files, dets, trig, signal=AppSignal(emb))
            assert n_calls == 1 + floor((40 - 1) / 16) == trig.calls + 1


# ---- D4 final-review fixes ----
@pytest.mark.parametrize("W", [16, 64, 128, 256])
@pytest.mark.parametrize("n", [2, 17, 129, 130, 145, 257, 604, 1203])
@pytest.mark.parametrize("confs", [[1.0, 1.0], []], ids=["never", "always"])
def test_windowed_total_is_cap_any_W(W, n, confs):
    calls = sim(n, confs, W=W, A=W // 16)
    assert len(calls) == 1 + (n - 1) // 16


def test_parse_windowed_rejects_bad_W_and_gaps(tmp_path):
    p = tmp_path / "c.json"
    for bad in ({**D4, "W": 100, "A": 6}, {**D4, "max_gap": 4}, {**D4, "min_gap": 0},
                {**D4, "min_gap": 0, "max_gap": 0}):
        p.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            parse_trigger_config(p)
    p.write_text(json.dumps({**D4, "min_gap": 8, "max_gap": 8}))
    assert parse_trigger_config(p)[0]["max_gap"] == 8


@pytest.mark.parametrize("confs", [[1.0, 1.0], []], ids=["never", "always"])
def test_windowed_instance_reuse_resets(confs):
    t = WindowedTrigger(0.5, 0.25)
    first = sim(300, confs, trig=t)
    fresh = sim(300, confs)
    # second use of the same instance: calls counter restarts too
    calls, since = [1], 0
    for f in range(2, 301):
        if t(FrameState(frame=f, frames_since_call=since, track_confs=list(confs), n_frames=300)):
            calls.append(f)
            since = 0
        else:
            since += 1
    assert first == fresh == calls
    assert t.calls == len(calls) - 1


# ---- D5: budget 12 ----
D5 = {**D4, "tau": 0.811842942237854, "budget": 12, "W": 96, "A": 8, "B": 2,
      "min_gap": 6, "max_gap": 16}


def test_parse_windowed_budget12(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(D5))
    params, _, rule = parse_trigger_config_rule(p)
    assert rule == "windowed_app" and params["budget"] == 12 and params["W"] == 96
    assert split_trigger_params(params)[0]["A"] == 8
    for bad in ({**D5, "budget": 8}, {**D5, "W": 100}, {**D5, "A": 9},
                {**D5, "W": 128, "A": 8}, {**D5, "budget": 12, "W": 96, "A": 6}):
        p.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            parse_trigger_config(p)
    d4 = json.loads((ROOT / "configs/d4_attempt01.json").read_text())
    p.write_text(json.dumps(d4))
    assert parse_trigger_config(p)[0]["budget"] == 16
    p.write_text(json.dumps({**D4, "W": 96, "A": 6}))  # 96 = 6 * 16 still fine for 16
    assert parse_trigger_config(p)[0]["A"] == 6


def test_attempt01_config_parses():
    params, _, rule = parse_trigger_config_rule(ROOT / "configs/d5_attempt01.json")
    assert rule == "windowed_app"
    assert (params["budget"], params["W"], params["A"], params["B"], params["min_gap"],
            params["max_gap"], params["phi"], params["tau"], params["embed_device"]) == (
        12, 96, 8, 2, 6, 16, 0.25, 0.811842942237854, "cuda")


@pytest.mark.parametrize("n", [2, 13, 97, 98, 109, 193, 1203])
@pytest.mark.parametrize("confs", [[1.0, 1.0], []], ids=["never", "always"])
def test_windowed_budget12_total_is_cap(n, confs):
    calls = sim(n, confs, W=96, A=8, budget=12, min_gap=6, max_gap=16)
    assert len(calls) == 1 + (n - 1) // 12
    if n >= 97:
        assert min(np.diff(calls)) >= 2


@pytest.mark.parametrize("n", [2, 13, 97, 1203])
def test_stride12_calls(n):
    from sdb.track import stride_schedule
    for p in range(12):
        sch = stride_schedule(12, p)
        calls = [1] + [t for t in range(2, n + 1)
                       if sch(FrameState(frame=t, frames_since_call=1, track_confs=[]))]
        assert calls[0] == 1
        # frame 1 is forced by run_sequence on top of frames 1 + p, 13 + p, ...
        assert len(calls) == len(range(1 + p, n + 1, 12)) + (1 if p else 0)


# ---- D6: windowed_policy ----
def _policy_cfg(tmp_path, **over):
    import joblib
    m = tmp_path / "m.joblib"
    joblib.dump({"x": 1}, m)
    cfg = {"rule": "windowed_policy", "budget": 12, "W": 96, "A": 8, "B": 2, "min_gap": 9,
           "max_gap": 16, "theta": 0.3, "model_path": str(m),
           "model_sha256": hashlib.sha256(m.read_bytes()).hexdigest(),
           "embed_model": "resnet18_imagenet1k_v1", "embed_device": "cuda"}
    cfg.update(over)
    p = tmp_path / "c.json"
    p.write_text(json.dumps(cfg))
    return p


def test_parse_windowed_policy(tmp_path):
    params, sha, rule = parse_trigger_config_rule(_policy_cfg(tmp_path))
    assert rule == "windowed_policy" and params["theta"] == 0.3 and params["W"] == 96
    kw, emb = split_trigger_params(params)
    assert emb == {"embed_model": "resnet18_imagenet1k_v1", "embed_device": "cuda"}
    assert set(kw) == {"W", "A", "B", "min_gap", "max_gap", "budget", "theta", "model_path",
                       "model_sha256"}


@pytest.mark.parametrize("over", [{"budget": 16, "W": 96, "A": 6}, {"A": 7}, {"extra": 1},
                                  {"theta": None}, {"theta": "x"}, {"model_sha256": "0" * 64},
                                  {"model_path": "/nonexistent/m.joblib"}])
def test_parse_windowed_policy_rejects(tmp_path, over):
    with pytest.raises(ValueError):
        parse_trigger_config_rule(_policy_cfg(tmp_path, **over))


def test_parse_windowed_policy_missing_key(tmp_path):
    p = _policy_cfg(tmp_path)
    cfg = json.loads(p.read_text())
    del cfg["model_sha256"]
    p.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="missing"):
        parse_trigger_config_rule(p)


def test_parse_windowed_policy_theta_quantile(tmp_path):
    params, _, _ = parse_trigger_config_rule(_policy_cfg(tmp_path, theta_quantile=0.7, theta_warmup=20))
    kw, _ = split_trigger_params(params)
    assert kw["theta_quantile"] == 0.7 and kw["theta_warmup"] == 20


@pytest.mark.parametrize("over", [{"theta_quantile": 0.7}, {"theta_warmup": 20},
                                  {"theta_quantile": 1.0, "theta_warmup": 20},
                                  {"theta_quantile": 0.0, "theta_warmup": 20},
                                  {"theta_quantile": 0.7, "theta_warmup": 0},
                                  {"theta_quantile": 0.7, "theta_warmup": 2.5}])
def test_parse_windowed_policy_theta_quantile_rejects(tmp_path, over):
    with pytest.raises(ValueError):
        parse_trigger_config_rule(_policy_cfg(tmp_path, **over))
