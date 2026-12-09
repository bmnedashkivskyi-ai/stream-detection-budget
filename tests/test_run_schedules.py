import hashlib
from pathlib import Path
import json

import pytest

from sdb.run_schedules import build_meta, main, meta_path


def _args(tmp_path, seqs, cfg=None):
    a = ["--data", str(tmp_path), "--dets", str(tmp_path), "--seqs", *seqs,
         "--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "o.csv")]
    return a + (["--schedules", "trigger", "--trigger-config", str(cfg)] if cfg else [])


def test_duplicate_seqs_rejected_before_work(tmp_path):
    out = tmp_path / "o.csv"
    out.write_text("stale")
    with pytest.raises(SystemExit) as e:
        main(_args(tmp_path, ["a", "b", "a"]))
    assert e.value.code == 2
    assert out.read_text() == "stale"  # rejected before anything was touched


def test_stale_out_and_meta_removed_at_start(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"rule": "frac_low_conf", "tau": 0.5, "phi": 0.25,
                               "c_max": 4, "budget": 16}))
    out = tmp_path / "o.csv"
    out.write_text("stale")
    meta_path(out).write_text("stale")
    with pytest.raises(Exception):  # validation passes; the job fails (no data)
        main(_args(tmp_path, ["a"], cfg))
    assert not out.exists() and not meta_path(out).exists()


def test_build_meta(tmp_path):
    (tmp_path / "a.npz").write_bytes(b"abc")
    m = build_meta(["x", "--y"], tmp_path, ["a"], "f" * 64)
    assert m["dets_sha256"] == {"a": hashlib.sha256(b"abc").hexdigest()}
    assert m["config_sha256"] == "f" * 64 and m["argv"] == ["x", "--y"]
    assert len(m["git_commit"]) == 40 and isinstance(m["git_dirty"], bool)
    assert m["utc_timestamp"].endswith("+00:00")
    assert build_meta([], tmp_path, ["a"], "")["config_sha256"] is None


def test_run_schedules_kalman_stride_smoke(tmp_path, make_dataset):
    import csv
    from sdb.run_schedules import FIELDS
    seqs = make_dataset(tmp_path)
    out = tmp_path / "o.csv"
    rc = main(["--data", str(tmp_path), "--dets", str(tmp_path), "--seqs", *seqs,
               "--tracker", "kalman", "--schedules", "every", "stride16",
               "--runs", str(tmp_path / "runs"), "--out", str(out), "--workers", "2"])
    assert rc == 0
    with open(out, newline="") as fh:
        rd = csv.DictReader(fh)
        rows = list(rd)
        assert rd.fieldnames == FIELDS
    assert len(rows) == 2 + 2 * 16      # every + 16 phases, per sequence = 34
    assert json.loads(meta_path(out).read_text())["tracker"] == "kalman"
    tm = json.loads(out.with_name(out.name + ".timing.json").read_text())
    assert len(tm["jobs"]) == 34 and tm["jobs"][0]["frames"] == 40
    assert tm["jobs"][0]["kalman_ms_mean"] > 0 and "embed_ms_mean" not in tm["jobs"][0]


def test_run_schedules_kalman_trigger_timing(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path)
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({
        "rule": "frac_low_conf_app_unc", "tau": 1.01, "phi": 0.25, "c_max": 4, "budget": 16,
        "min_gap": 0, "embed_model": "resnet18_imagenet1k_v1", "embed_device": "cpu"}))
    out = tmp_path / "o.csv"
    rc = main(_args(tmp_path, seqs, cfg) + ["--tracker", "kalman", "--workers", "2"])
    assert rc == 0
    tm = json.loads(out.with_name(out.name + ".timing.json").read_text())
    j = tm["jobs"][0]
    assert {"embed_ms_mean", "embed_ms_median", "decode_ms_mean", "kalman_ms_mean",
            "kalman_ms_median", "frames"} <= set(j)
    assert j["embed_ms_mean"] > 0
    assert len(out.read_text().splitlines()) == 3


def _cfg(tmp_path, rule):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({
        "rule": rule, "tau": 1.01, "phi": 0.25, "c_max": 4, "budget": 16, "min_gap": 0,
        "embed_model": "resnet18_imagenet1k_v1", "embed_device": "cpu"}))
    return cfg


@pytest.mark.parametrize("rule,tracker", [("frac_low_conf_app", "kalman"),
                                          ("frac_low_conf_app_unc", "lk")])
def test_rule_tracker_mismatch_rejected(tmp_path, rule, tracker):
    out = tmp_path / "o.csv"
    out.write_text("stale")
    with pytest.raises(SystemExit) as e:
        main(_args(tmp_path, ["a"], _cfg(tmp_path, rule)) + ["--tracker", tracker])
    assert e.value.code == 2
    assert not (tmp_path / "runs").exists()
    assert out.read_text() == "stale"  # rejected call deletes nothing


def test_null_tau_rejected_keeps_stale(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"rule": "frac_low_conf", "tau": None, "phi": 0.25,
                               "c_max": 4, "budget": 16}))
    out = tmp_path / "o.csv"
    out.write_text("stale")
    with pytest.raises(ValueError):
        main(_args(tmp_path, ["a"], cfg))
    assert out.read_text() == "stale"


def test_lk_d3_only_trigger_job_embeds(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path)
    out = tmp_path / "o.csv"
    args = ["--data", str(tmp_path), "--dets", str(tmp_path), "--seqs", *seqs,
            "--runs", str(tmp_path / "runs"), "--out", str(out),
            "--schedules", "every", "trigger",
            "--trigger-config", str(_cfg(tmp_path, "frac_low_conf_app")),
            "--tracker", "lk", "--workers", "2"]
    assert main(args) == 0
    tm = json.loads(out.with_name(out.name + ".timing.json").read_text())
    # every-schedule jobs get no signal, hence no timing entry at all
    assert len(tm["jobs"]) == 2 and all(j["schedule"] == "trigger" for j in tm["jobs"])
    assert all(j["embed_ms_mean"] > 0 and "decode_ms_mean" in j for j in tm["jobs"])
    assert len(out.read_text().splitlines()) == 1 + 2 * 2  # every + trigger rows


def test_run_schedules_lk_app_trigger_timing(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path)
    out = tmp_path / "o.csv"
    rc = main(_args(tmp_path, seqs, _cfg(tmp_path, "frac_low_conf_app"))
              + ["--tracker", "lk", "--workers", "2"])
    assert rc == 0
    assert json.loads(meta_path(out).read_text())["tracker"] == "lk"
    tm = json.loads(out.with_name(out.name + ".timing.json").read_text())
    j = tm["jobs"][0]
    assert tm["tracker"] == "lk" and len(tm["jobs"]) == 2
    assert {"embed_ms_mean", "decode_ms_mean", "flow_ms_mean", "flow_ms_median",
            "frames"} <= set(j) and "kalman_ms_mean" not in j
    assert j["flow_ms_mean"] > 0 and j["embed_ms_mean"] > 0


def test_summarize_timing_flow():
    from sdb.run_schedules import summarize_timing
    s = summarize_timing({"flow_ms": [0.0, 2.0, 4.0]}, 3)
    assert s["flow_ms_mean"] == 2.0 and s["flow_ms_median"] == 2.0


def test_windowed_trigger_run_and_rule_tracker(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path)
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({
        "rule": "windowed_app", "tau": 1.01, "phi": 0.25, "budget": 16, "W": 128, "A": 8,
        "B": 2, "min_gap": 8, "max_gap": 32,
        "embed_model": "resnet18_imagenet1k_v1", "embed_device": "cpu"}))
    out = tmp_path / "o.csv"
    with pytest.raises(SystemExit) as e:   # needs LK
        main(_args(tmp_path, seqs, cfg) + ["--tracker", "kalman"])
    assert e.value.code == 2
    assert main(_args(tmp_path, seqs, cfg) + ["--tracker", "lk", "--workers", "2"]) == 0
    import csv
    with open(out, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [int(r["calls"]) for r in rows] == [1 + 39 // 16] * 2


# ---- D5: budget 12, stride8 / stride12 ----
D5_CFG = {"rule": "windowed_app", "tau": 1.01, "phi": 0.25, "budget": 12, "W": 96, "A": 8,
          "B": 2, "min_gap": 6, "max_gap": 16,
          "embed_model": "resnet18_imagenet1k_v1", "embed_device": "cpu"}


def test_cap_violations_uses_given_budget():
    from sdb.run_schedules import cap_violations
    info = {("trigger", -1, "a"): (4, 40), ("trigger", -1, "b"): (5, 40),
            ("stride12", 3, "a"): (99, 40)}
    assert cap_violations(info, 12) == [("b", 5, 40)]      # cap 1 + 39 // 12 = 4
    assert cap_violations(info, 16) == [("a", 4, 40), ("b", 5, 40)]  # cap 3


def test_cap_violation_exit_2_budget12(tmp_path, monkeypatch, capsys):
    import sdb.run_schedules as rs

    class FakePool:
        def __init__(self, n): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def imap_unordered(self, fn, jobs, chunksize=1):
            for s, p, q, _d, _dd, runs, *_ in jobs:   # a tracker file per job, as _job writes
                f = rs.run_dir(Path(runs), s, p) / f"{q}.txt"
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text("")
            return [(s, p, q, 5 if s == "trigger" else 1, 40, None)
                    for s, p, q, *_ in jobs]

    class FakeCtx:
        Pool = FakePool

    monkeypatch.setattr(rs.mp, "get_context", lambda name: FakeCtx())
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps(D5_CFG))
    (tmp_path / "a.npz").write_bytes(b"x")  # hashed for the resume fingerprint only
    assert main(_args(tmp_path, ["a"], cfg)) == 2
    assert "CAP VIOLATION a: 5 calls > 4" in capsys.readouterr().err
    assert not (tmp_path / "o.csv").exists()


def test_budget12_trigger_row_at_cap_written(tmp_path, make_dataset):
    import csv
    seqs = make_dataset(tmp_path)
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps(D5_CFG))
    out = tmp_path / "o.csv"
    assert main(_args(tmp_path, seqs, cfg) + ["--workers", "2"]) == 0
    rows = list(csv.DictReader(open(out, newline="")))
    assert len(rows) == 2 and all(r["schedule"] == "trigger" for r in rows)
    assert all(int(r["calls"]) == 1 + 39 // 12 == 4 for r in rows)  # 4 > 1 + 39 // 16


def test_stride8_stride12_phases_and_run_dirs(tmp_path, make_dataset):
    import csv
    seqs = make_dataset(tmp_path, n_seq=1)
    out = tmp_path / "o.csv"
    rc = main(["--data", str(tmp_path), "--dets", str(tmp_path), "--seqs", *seqs,
               "--schedules", "stride8", "stride12", "--runs", str(tmp_path / "runs"),
               "--out", str(out), "--workers", "2"])
    assert rc == 0
    rows = list(csv.DictReader(open(out, newline="")))
    assert [(r["schedule"], int(r["phase"])) for r in rows] == (
        [("stride8", p) for p in range(8)] + [("stride12", p) for p in range(12)])
    for p in range(8):
        assert (tmp_path / "runs" / f"stride8_p{p}" / f"{seqs[0]}.txt").exists()
    for p in range(12):
        assert (tmp_path / "runs" / f"stride12_p{p}" / f"{seqs[0]}.txt").exists()
    calls = {(r["schedule"], int(r["phase"])): int(r["calls"]) for r in rows}
    assert calls[("stride8", 0)] == 1 + 39 // 8 and calls[("stride12", 0)] == 1 + 39 // 12


def test_windowed_policy_sha_mismatch_rejected_before_any_job(tmp_path):
    import joblib
    m = tmp_path / "m.joblib"
    joblib.dump({"x": 1}, m)
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({
        "rule": "windowed_policy", "budget": 12, "W": 96, "A": 8, "B": 2, "min_gap": 9,
        "max_gap": 16, "theta": 0.3, "model_path": str(m), "model_sha256": "0" * 64,
        "embed_model": "resnet18_imagenet1k_v1", "embed_device": "cpu"}))
    with pytest.raises(ValueError, match="sha256"):
        main(_args(tmp_path, ["a"], cfg))
    assert not (tmp_path / "runs").exists() and not (tmp_path / "o.csv").exists()


# ---- D8: --tracker raft ----
def _raft_setup(tmp_path, make_dataset, n_cache=None, scale=0.5, updates=12):
    import numpy as np
    seqs = make_dataset(tmp_path, n_seq=2, n_frames=40)
    cfg = tmp_path / "carrier.json"
    cfg.write_text(json.dumps({"carrier": "raft", "flow_scale": scale, "num_flow_updates": updates,
                               "inner": 0.8, "scale_est": True, "agg": "median"}))
    cache = tmp_path / "flow" / f"s{scale}_u{updates}"
    cache.mkdir(parents=True)
    for i, q in enumerate(seqs):
        n = 39 if (n_cache is None or i == 0) else n_cache
        fl = np.zeros((n, 2, 32, 48), np.float16)
        fl[:, 0] = 0.5
        np.save(cache / f"{q}.npy", fl)
        (cache / f"{q}.timing.json").write_text(json.dumps(
            {"seq": q, "scale": scale, "updates": updates, "limit": None}))
    return seqs, cfg, cache


def _raft_args(tmp_path, seqs, cfg, cache, schedules=("stride12",)):
    return ["--data", str(tmp_path), "--dets", str(tmp_path), "--seqs", *seqs,
            "--tracker", "raft", "--schedules", *schedules, "--flow-cache", str(cache),
            "--carrier-config", str(cfg), "--runs", str(tmp_path / "runs"),
            "--out", str(tmp_path / "o.csv"), "--workers", "2"]


def test_raft_runner_smoke_rows_and_meta(tmp_path, make_dataset):
    import csv
    seqs, cfg, cache = _raft_setup(tmp_path, make_dataset)
    assert main(_raft_args(tmp_path, seqs, cfg, cache)) == 0
    with open(tmp_path / "o.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2 * 12
    m = json.loads(meta_path(tmp_path / "o.csv").read_text())
    assert m["tracker"] == "raft"
    assert m["carrier_config_sha256"] == hashlib.sha256(cfg.read_bytes()).hexdigest()


def test_raft_runner_wrong_cache_length_before_any_job(tmp_path, make_dataset):
    seqs, cfg, cache = _raft_setup(tmp_path, make_dataset, n_cache=30)
    with pytest.raises(Exception, match="flow cache"):
        main(_raft_args(tmp_path, seqs, cfg, cache))
    assert not (tmp_path / "runs").exists()      # no job ran


def test_raft_runner_argument_errors(tmp_path, make_dataset, capsys):
    seqs, cfg, cache = _raft_setup(tmp_path, make_dataset)
    base = _raft_args(tmp_path, seqs, cfg, cache)
    for drop in ("--flow-cache", "--carrier-config"):
        i = base.index(drop)
        with pytest.raises(SystemExit):
            main(base[:i] + base[i + 2:])
    dummy = tmp_path / "trig.json"
    dummy.write_text("{}")
    with pytest.raises(SystemExit):              # trigger not supported with raft
        main(_raft_args(tmp_path, seqs, cfg, cache, schedules=("trigger",))
             + ["--trigger-config", str(dummy)])
    assert "supports every/stride4/stride8/stride12/stride16 only" in capsys.readouterr().err
    wrong = tmp_path / "flow" / "s1.0_u12"       # directory does not match the config
    wrong.mkdir()
    with pytest.raises(SystemExit):
        main(_raft_args(tmp_path, seqs, cfg, wrong))
    with pytest.raises(SystemExit):              # lk with raft-only options
        main(base + ["--tracker", "lk"])


@pytest.mark.parametrize("edit", [dict(scale=1.0), dict(updates=6), dict(limit=40), "missing"])
def test_raft_runner_timing_json_must_match_config(tmp_path, make_dataset, edit):
    seqs, cfg, cache = _raft_setup(tmp_path, make_dataset)
    tj = cache / f"{seqs[1]}.timing.json"
    if edit == "missing":
        tj.unlink()
    else:
        d = json.loads(tj.read_text())
        d.update(edit)
        tj.write_text(json.dumps(d))
    with pytest.raises(Exception, match="timing"):
        main(_raft_args(tmp_path, seqs, cfg, cache))
    assert not (tmp_path / "runs").exists()


def test_build_meta_carrier_sha_only_when_given(tmp_path):
    (tmp_path / "a.npz").write_bytes(b"abc")
    assert "carrier_config_sha256" not in build_meta([], tmp_path, ["a"], "")
    assert build_meta([], tmp_path, ["a"], "", "raft", "ab" * 32)["carrier_config_sha256"] == "ab" * 32


# ---- D9: --tracker light ----
def _light_setup(tmp_path, make_dataset, n_cache=None, model="mobilenet_v3_large_fpn", cfg_model=None,
                 extra_cfg=None):
    import numpy as np
    seqs = make_dataset(tmp_path, n_seq=2, n_frames=40)
    cfg = tmp_path / "light.json"
    cfg.write_text(json.dumps({"carrier": "light", "light_model": cfg_model or model,
                               "light_score": 0.5, "snap_iou": 0.5, "snap": "replace",
                               **(extra_cfg or {})}))
    cache = tmp_path / "light"
    cache.mkdir()
    for i, q in enumerate(seqs):
        d = dict(np.load(tmp_path / f"{q}.npz"))
        if n_cache is not None and i == 1:
            d["n_frames"] = np.int32(n_cache)
        np.savez(cache / f"{q}.npz", **d, model=np.array(model))
    return seqs, cfg, cache


def _light_args(tmp_path, seqs, cfg, cache, schedules=("stride12",)):
    return ["--data", str(tmp_path), "--dets", str(tmp_path), "--seqs", *seqs,
            "--tracker", "light", "--schedules", *schedules, "--light-dets", str(cache),
            "--carrier-config", str(cfg), "--runs", str(tmp_path / "runs"),
            "--out", str(tmp_path / "o.csv"), "--workers", "2"]


def test_light_runner_smoke_rows_and_meta(tmp_path, make_dataset):
    import csv
    seqs, cfg, cache = _light_setup(tmp_path, make_dataset)
    assert main(_light_args(tmp_path, seqs, cfg, cache)) == 0
    with open(tmp_path / "o.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2 * 12
    m = json.loads(meta_path(tmp_path / "o.csv").read_text())
    assert m["tracker"] == "light"
    assert m["carrier_config_sha256"] == hashlib.sha256(cfg.read_bytes()).hexdigest()
    assert m["light_dets_sha256"] == {q: hashlib.sha256((cache / f"{q}.npz").read_bytes()).hexdigest()
                                      for q in seqs}


def test_light_dets_sha_only_for_light(tmp_path):
    (tmp_path / "a.npz").write_bytes(b"abc")
    assert "light_dets_sha256" not in build_meta([], tmp_path, ["a"], "")
    assert build_meta([], tmp_path, ["a"], "", "light", "ab" * 32, tmp_path)["light_dets_sha256"] == \
        {"a": hashlib.sha256(b"abc").hexdigest()}


def test_light_runner_stride8_supported(tmp_path, make_dataset):
    seqs, cfg, cache = _light_setup(tmp_path, make_dataset)
    assert main(_light_args(tmp_path, seqs, cfg, cache, schedules=("stride8",))) == 0


def test_light_runner_wrong_cache_length_before_any_job(tmp_path, make_dataset):
    seqs, cfg, cache = _light_setup(tmp_path, make_dataset, n_cache=30)
    with pytest.raises(Exception, match="light cache"):
        main(_light_args(tmp_path, seqs, cfg, cache))
    assert not (tmp_path / "runs").exists()


def test_light_runner_model_mismatch_or_missing_before_any_job(tmp_path, make_dataset):
    seqs, cfg, cache = _light_setup(tmp_path, make_dataset, cfg_model="mobilenet_v3_large_320_fpn")
    with pytest.raises(Exception, match="model"):
        main(_light_args(tmp_path, seqs, cfg, cache))
    assert not (tmp_path / "runs").exists()
    import numpy as np
    d = dict(np.load(cache / f"{seqs[0]}.npz"))
    del d["model"]
    np.savez(cache / f"{seqs[0]}.npz", **d)
    cfg.write_text(json.dumps({"carrier": "light", "light_model": "mobilenet_v3_large_fpn",
                               "light_score": 0.5, "snap_iou": 0.5, "snap": "replace"}))
    with pytest.raises(Exception, match="model"):
        main(_light_args(tmp_path, seqs, cfg, cache))


def test_light_runner_argument_errors(tmp_path, make_dataset):
    seqs, cfg, cache = _light_setup(tmp_path, make_dataset)
    base = _light_args(tmp_path, seqs, cfg, cache)
    for drop in ("--light-dets", "--carrier-config"):
        i = base.index(drop)
        with pytest.raises(SystemExit):
            main(base[:i] + base[i + 2:])
    dummy = tmp_path / "trig.json"
    dummy.write_text("{}")
    with pytest.raises(SystemExit):
        main(_light_args(tmp_path, seqs, cfg, cache, schedules=("trigger",)) + ["--trigger-config", str(dummy)])
    with pytest.raises(SystemExit):              # lk with light-only options
        main(base + ["--tracker", "lk"])
    with pytest.raises(SystemExit):              # raft config for the light tracker
        raftcfg = tmp_path / "r.json"
        raftcfg.write_text(json.dumps({"carrier": "raft", "flow_scale": 0.5, "num_flow_updates": 12,
                                       "inner": 0.8, "scale_est": True, "agg": "median"}))
        main(_light_args(tmp_path, seqs, raftcfg, cache))


def test_light_runner_amb_iou_passthrough_and_timing_counts(tmp_path, make_dataset):
    import csv
    seqs, cfg, cache = _light_setup(tmp_path, make_dataset, extra_cfg={"amb_iou": 0.3})
    assert main(_light_args(tmp_path, seqs, cfg, cache)) == 0
    m = json.loads(meta_path(tmp_path / "o.csv").read_text())
    assert m["carrier_config_sha256"] == hashlib.sha256(cfg.read_bytes()).hexdigest()
    tm = json.loads((tmp_path / "o.csv.timing.json").read_text())
    assert tm["tracker"] == "light" and len(tm["jobs"]) == 2 * 12
    for j in tm["jobs"]:
        assert j["snap_pairs"] >= 0 and 0 <= j["snap_vetoed"] <= j["snap_pairs"]
    assert sum(j["snap_pairs"] for j in tm["jobs"]) > 0
    with open(tmp_path / "o.csv", newline="") as fh:
        assert len(list(csv.DictReader(fh))) == 24      # timing never enters the CSV


def test_light_runner_amb_iou_changes_output_when_everything_is_ambiguous(tmp_path, make_dataset):
    import csv
    import numpy as np
    seqs, cfg, cache = _light_setup(tmp_path, make_dataset, extra_cfg={"amb_iou": 0.3})
    # every light box duplicated: every pair is ambiguous, so all pairs are vetoed
    for q in seqs:
        d = dict(np.load(cache / f"{q}.npz"))
        for k in ("boxes", "scores", "frame"):
            d[k] = np.concatenate([d[k], d[k]])
        np.savez(cache / f"{q}.npz", **d)
    assert main(_light_args(tmp_path, seqs, cfg, cache)) == 0
    tm = json.loads((tmp_path / "o.csv.timing.json").read_text())
    tot = sum(j["snap_pairs"] for j in tm["jobs"])
    assert tot > 0 and sum(j["snap_vetoed"] for j in tm["jobs"]) == tot


def test_summarize_timing_snap_counts():
    from sdb.run_schedules import summarize_timing
    s = summarize_timing({"flow_ms": [0.0, 2.0], "snap_pairs": 5, "snap_vetoed": 2}, 2)
    assert s["snap_pairs"] == 5 and s["snap_vetoed"] == 2
    assert "snap_pairs" not in summarize_timing({"flow_ms": [1.0]}, 1)


# --- resumable runs (Ledger Ruling 2026-11-12 "Evaluation resumable by phase") ---

def _stride_args(tmp_path, seqs, out_name="o.csv", schedules=("stride8",), extra=()):
    return ["--data", str(tmp_path), "--dets", str(tmp_path), "--seqs", *seqs,
            "--schedules", *schedules, "--runs", str(tmp_path / "runs"),
            "--out", str(tmp_path / out_name), "--workers", "2", *extra]


def _mot_mtimes(runs):
    return {p.relative_to(runs): p.stat().st_mtime_ns for p in sorted(runs.rglob("*.txt"))}


def test_resume_after_eval_crash_gives_identical_csv(tmp_path, make_dataset, monkeypatch):
    import shutil
    import sdb.evaluate as ev
    seqs = make_dataset(tmp_path, n_seq=2)
    assert main(_stride_args(tmp_path, seqs, "ref.csv")) == 0
    ref = (tmp_path / "ref.csv").read_bytes()
    shutil.rmtree(tmp_path / "runs")
    shutil.rmtree(tmp_path / "runs.state")

    real, n = ev.evaluate, {"k": 0}

    def crash_on_fourth(*a, **k):
        n["k"] += 1
        if n["k"] == 4:
            raise RuntimeError("simulated crash")
        return real(*a, **k)
    monkeypatch.setattr(ev, "evaluate", crash_on_fourth)
    with pytest.raises(RuntimeError, match="simulated crash"):
        main(_stride_args(tmp_path, seqs))
    assert not (tmp_path / "o.csv").exists()
    before = _mot_mtimes(tmp_path / "runs")

    calls = []

    def counting(*a, **k):
        calls.append(Path(a[1]).name)
        return real(*a, **k)
    monkeypatch.setattr(ev, "evaluate", counting)
    assert main(_stride_args(tmp_path, seqs, extra=["--resume"])) == 0
    assert (tmp_path / "o.csv").read_bytes() == ref
    assert calls == [f"stride8_p{p}" for p in range(3, 8)]   # phases 0..2 were stored
    assert _mot_mtimes(tmp_path / "runs") == before          # no tracking job re-run
    assert json.loads(meta_path(tmp_path / "o.csv").read_text())["resumed"] is True


def test_resume_reruns_only_unfinished_tracking_jobs(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path, n_seq=2)
    assert main(_stride_args(tmp_path, seqs, "ref.csv")) == 0
    ref = (tmp_path / "ref.csv").read_bytes()
    state = tmp_path / "runs.state"
    # simulate a crash during tracking: one job unfinished, no evaluation done
    for p in state.glob("eval/*.json"):
        p.unlink()
    (state / "jobs" / f"stride8_p5__{seqs[1]}.json").unlink()
    (tmp_path / "runs" / "stride8_p5" / f"{seqs[1]}.txt").write_text("partial")
    before = _mot_mtimes(tmp_path / "runs")
    assert main(_stride_args(tmp_path, seqs, extra=["--resume"])) == 0
    after = _mot_mtimes(tmp_path / "runs")
    changed = {k for k in after if after[k] != before[k]}
    assert changed == {Path("stride8_p5") / f"{seqs[1]}.txt"}
    assert (tmp_path / "o.csv").read_bytes() == ref


def test_no_resume_clears_state_and_reruns_everything(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path, n_seq=1)
    assert main(_stride_args(tmp_path, seqs)) == 0
    first = (tmp_path / "o.csv").read_bytes()
    before = _mot_mtimes(tmp_path / "runs")
    (tmp_path / "runs.state" / "stray.json").write_text("{}")
    assert main(_stride_args(tmp_path, seqs)) == 0
    after = _mot_mtimes(tmp_path / "runs")
    assert all(after[k] != before[k] for k in before)
    assert not (tmp_path / "runs.state" / "stray.json").exists()
    assert (tmp_path / "o.csv").read_bytes() == first
    assert "resumed" not in json.loads(meta_path(tmp_path / "o.csv").read_text())


@pytest.mark.parametrize("change", ["schedules", "dets"])
def test_resume_refused_when_inputs_differ(tmp_path, make_dataset, change):
    import numpy as np
    seqs = make_dataset(tmp_path, n_seq=1)
    assert main(_stride_args(tmp_path, seqs)) == 0
    sch = ("stride8",)
    if change == "schedules":
        sch = ("stride12",)
    else:
        d = dict(np.load(tmp_path / f"{seqs[0]}.npz"))
        d["scores"] = d["scores"] * 0.5
        np.savez(tmp_path / f"{seqs[0]}.npz", **d)
    with pytest.raises(SystemExit) as e:
        main(_stride_args(tmp_path, seqs, schedules=sch, extra=["--resume"]))
    assert e.value.code == 2


def test_resume_without_state_is_refused(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path, n_seq=1)
    with pytest.raises(SystemExit) as e:
        main(_stride_args(tmp_path, seqs, extra=["--resume"]))
    assert e.value.code == 2


# --- review round 1 of the resume change: host-crash leftovers ---

def test_resume_reruns_job_whose_tracker_file_does_not_match_its_marker(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path, n_seq=2)
    assert main(_stride_args(tmp_path, seqs, "ref.csv")) == 0
    ref = (tmp_path / "ref.csv").read_bytes()
    mot = tmp_path / "runs" / "stride8_p2" / f"{seqs[0]}.txt"
    mot.write_text("")   # marker kept, data lost (ext4 after a host crash)
    assert main(_stride_args(tmp_path, seqs, extra=["--resume"])) == 0
    assert mot.stat().st_size > 0
    assert (tmp_path / "o.csv").read_bytes() == ref


def test_resume_reevaluates_when_a_tracker_file_changed_after_evaluation(tmp_path, make_dataset, monkeypatch):
    import sdb.evaluate as ev
    seqs = make_dataset(tmp_path, n_seq=1)
    assert main(_stride_args(tmp_path, seqs)) == 0
    state = tmp_path / "runs.state"
    mot = tmp_path / "runs" / "stride8_p4" / f"{seqs[0]}.txt"
    lines = mot.read_text().splitlines(keepends=True)   # stale against the stored evaluation:
    f0, i0, x0, *rest = lines[0].split(",")              # move one box by 1 px
    lines[0] = ",".join([f0, i0, f"{float(x0) + 1:.2f}", *rest])
    mot.write_text("".join(lines))
    marker = state / "jobs" / f"stride8_p4__{seqs[0]}.json"
    m = json.loads(marker.read_text())
    import hashlib as h
    m["mot_sha256"] = h.sha256(mot.read_bytes()).hexdigest()   # job marker agrees, eval does not
    marker.write_text(json.dumps(m))
    calls, real = [], ev.evaluate
    monkeypatch.setattr(ev, "evaluate", lambda *a, **k: calls.append(Path(a[1]).name) or real(*a, **k))
    assert main(_stride_args(tmp_path, seqs, extra=["--resume"])) == 0
    assert calls == ["stride8_p4"]


@pytest.mark.parametrize("which", ["job", "eval"])
def test_resume_treats_unreadable_state_files_as_absent(tmp_path, make_dataset, which):
    seqs = make_dataset(tmp_path, n_seq=1)
    assert main(_stride_args(tmp_path, seqs, "ref.csv")) == 0
    ref = (tmp_path / "ref.csv").read_bytes()
    state = tmp_path / "runs.state"
    f = (state / "jobs" / f"stride8_p1__{seqs[0]}.json") if which == "job" else (state / "eval" / "stride8_p1.json")
    f.write_text("")
    assert main(_stride_args(tmp_path, seqs, extra=["--resume"])) == 0
    assert (tmp_path / "o.csv").read_bytes() == ref


def test_resume_refused_when_gt_changed(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path, n_seq=1)
    assert main(_stride_args(tmp_path, seqs)) == 0
    gt = tmp_path / seqs[0] / "gt" / "gt.txt"
    gt.write_text(gt.read_text() + "\n")
    with pytest.raises(SystemExit) as e:
        main(_stride_args(tmp_path, seqs, extra=["--resume"]))
    assert e.value.code == 2


def test_summarize_timing_d11_counts():
    from sdb.run_schedules import summarize_timing
    s = summarize_timing({"flow_ms": [0.0, 2.0], "snap_pairs": 5, "snap_vetoed": 2,
                          "consist_rejected": 3, "reacq_snapped": 4}, 2)
    assert s["consist_rejected"] == 3 and s["reacq_snapped"] == 4 and s["snap_pairs"] == 5
    s = summarize_timing({"flow_ms": [1.0]}, 1)
    assert "consist_rejected" not in s and "reacq_snapped" not in s


# ---- D12: --tracker lkv ----
def _lkv_args(tmp_path, seqs, cfg, schedules=("stride12",), extra=()):
    return ["--data", str(tmp_path), "--dets", str(tmp_path), "--seqs", *seqs,
            "--tracker", "lkv", "--schedules", *schedules, "--carrier-config", str(cfg),
            "--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "o.csv"),
            "--workers", "2", *extra]


def test_lkv_runner_smoke_meta_and_timing(tmp_path, make_dataset):
    import csv
    seqs = make_dataset(tmp_path, n_seq=2, n_frames=40)
    cfg = tmp_path / "lkv.json"
    cfg.write_text(json.dumps({"carrier": "lkv", "vel_conf": 0.75, "vel_weight": 0.5}))
    assert main(_lkv_args(tmp_path, seqs, cfg)) == 0
    with open(tmp_path / "o.csv", newline="") as fh:
        assert len(list(csv.DictReader(fh))) == 2 * 12
    m = json.loads(meta_path(tmp_path / "o.csv").read_text())
    assert m["tracker"] == "lkv"
    assert m["carrier_config_sha256"] == hashlib.sha256(cfg.read_bytes()).hexdigest()
    assert "light_dets_sha256" not in m
    from sdb.run_schedules import timing_path
    jobs = json.loads(timing_path(tmp_path / "o.csv").read_text())["jobs"]
    assert len(jobs) == 2 * 12
    assert all(j["lk_steps"] > 0 and 0 <= j["vel_steps"] <= j["lk_steps"] for j in jobs)


def test_lkv_runner_argument_errors(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path, n_seq=1, n_frames=20)
    cfg = tmp_path / "lkv.json"
    cfg.write_text(json.dumps({"carrier": "lkv", "vel_conf": 0, "vel_weight": 0.5}))
    with pytest.raises(SystemExit):
        main(_lkv_args(tmp_path, seqs, cfg))                  # vel_conf 0 rejected
    cfg.write_text(json.dumps({"carrier": "lkv", "vel_conf": 0.5, "vel_weight": 0.5}))
    base = _lkv_args(tmp_path, seqs, cfg)
    with pytest.raises(SystemExit):
        main(base[:base.index("--carrier-config")] + base[base.index("--carrier-config") + 2:])
    with pytest.raises(SystemExit):
        main(_lkv_args(tmp_path, seqs, cfg, extra=("--light-dets", str(tmp_path))))


def test_summarize_timing_copies_lkv_counts():
    from sdb.run_schedules import summarize_timing
    out = summarize_timing({"lk_steps": 10, "vel_steps": 3}, 5)
    assert out["lk_steps"] == 10 and out["vel_steps"] == 3
    assert "lk_steps" not in summarize_timing({}, 5)


# ---- D13: --tracker lkb ----
def _lkb_args(tmp_path, seqs, cfg, schedules=("stride12",), extra=()):
    return ["--data", str(tmp_path), "--dets", str(tmp_path), "--seqs", *seqs,
            "--tracker", "lkb", "--schedules", *schedules, "--carrier-config", str(cfg),
            "--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "o.csv"),
            "--workers", "2", *extra]


def test_lkb_runner_smoke_meta_and_timing(tmp_path, make_dataset):
    import csv
    seqs = make_dataset(tmp_path, n_seq=2, n_frames=40)
    cfg = tmp_path / "lkb.json"
    cfg.write_text(json.dumps({"carrier": "lkb", "bg_tol": 1.0, "fg_min": 0.25}))
    assert main(_lkb_args(tmp_path, seqs, cfg)) == 0
    with open(tmp_path / "o.csv", newline="") as fh:
        assert len(list(csv.DictReader(fh))) == 2 * 12
    m = json.loads(meta_path(tmp_path / "o.csv").read_text())
    assert m["tracker"] == "lkb"
    assert m["carrier_config_sha256"] == hashlib.sha256(cfg.read_bytes()).hexdigest()
    assert "light_dets_sha256" not in m
    from sdb.run_schedules import timing_path
    jobs = json.loads(timing_path(tmp_path / "o.csv").read_text())["jobs"]
    assert len(jobs) == 2 * 12
    assert all(j["lk_steps"] > 0 and 0 <= j["masked_steps"] <= j["lk_steps"]
               and 0 <= j["dropped_steps"] <= j["masked_steps"]
               and 0 < j["bg_frames"] <= 39 for j in jobs)


def test_lkb_runner_argument_errors(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path, n_seq=1, n_frames=20)
    cfg = tmp_path / "lkb.json"
    cfg.write_text(json.dumps({"carrier": "lkb", "bg_tol": 0, "fg_min": 0.25}))
    with pytest.raises(SystemExit):
        main(_lkb_args(tmp_path, seqs, cfg))                  # bg_tol 0 rejected
    cfg.write_text(json.dumps({"carrier": "lkb", "bg_tol": 1.0, "fg_min": 0.25}))
    base = _lkb_args(tmp_path, seqs, cfg)
    with pytest.raises(SystemExit):
        main(base[:base.index("--carrier-config")] + base[base.index("--carrier-config") + 2:])
    with pytest.raises(SystemExit):
        main(_lkb_args(tmp_path, seqs, cfg, extra=("--light-dets", str(tmp_path))))
    with pytest.raises(SystemExit):
        main(_lkb_args(tmp_path, seqs, cfg, schedules=("trigger",)))   # fixed strides only


def test_summarize_timing_copies_lkb_counts():
    from sdb.run_schedules import summarize_timing
    out = summarize_timing({"lk_steps": 10, "bg_frames": 7, "masked_steps": 3, "dropped_steps": 2}, 5)
    assert (out["lk_steps"], out["bg_frames"], out["masked_steps"], out["dropped_steps"]) == (10, 7, 3, 2)
    assert "bg_frames" not in summarize_timing({}, 5)


# ---- D15: --tracker lightb ----
LIGHTB01 = {"carrier": "lightb", "light_model": "mobilenet_v3_large_fpn", "light_score": 0.5,
            "snap_iou": 0.5, "snap": "replace", "amb_iou": 0.3, "bg_tol": 1.0, "fg_min": 0.25}


def _lightb_setup(tmp_path, make_dataset, **kw):
    seqs, _, cache = _light_setup(tmp_path, make_dataset, **kw)
    cfg = tmp_path / "lightb.json"
    cfg.write_text(json.dumps(LIGHTB01))
    return seqs, cfg, cache


def _lightb_args(tmp_path, seqs, cfg, cache, schedules=("stride12",)):
    a = _light_args(tmp_path, seqs, cfg, cache, schedules)
    a[a.index("light")] = "lightb"
    return a


def test_lightb_runner_smoke_meta_timing_and_fingerprint(tmp_path, make_dataset):
    import csv
    seqs, cfg, cache = _lightb_setup(tmp_path, make_dataset)
    assert main(_lightb_args(tmp_path, seqs, cfg, cache)) == 0
    with open(tmp_path / "o.csv", newline="") as fh:
        assert len(list(csv.DictReader(fh))) == 2 * 12
    m = json.loads(meta_path(tmp_path / "o.csv").read_text())
    assert m["tracker"] == "lightb"
    assert m["carrier_config_sha256"] == hashlib.sha256(cfg.read_bytes()).hexdigest()
    want = {q: hashlib.sha256((cache / f"{q}.npz").read_bytes()).hexdigest() for q in seqs}
    assert m["light_dets_sha256"] == want
    assert m["dets_sha256"] == {q: hashlib.sha256((tmp_path / f"{q}.npz").read_bytes()).hexdigest()
                                for q in seqs}
    tm = json.loads((tmp_path / "o.csv.timing.json").read_text())
    assert tm["tracker"] == "lightb" and len(tm["jobs"]) == 2 * 12
    for j in tm["jobs"]:
        assert j["lk_steps"] > 0 and 0 <= j["dropped_steps"] <= j["masked_steps"] <= j["lk_steps"]
        assert 0 < j["bg_frames"] <= 39 and 0 <= j["snap_vetoed"] <= j["snap_pairs"]
    assert sum(j["snap_pairs"] for j in tm["jobs"]) > 0
    fp = json.loads((tmp_path / "runs.state/fingerprint.json").read_text())
    assert fp["tracker"] == "lightb" and fp["light_dets_sha256"] == want
    assert main(_lightb_args(tmp_path, seqs, cfg, cache) + ["--resume"]) == 0


def test_lightb_runner_argument_errors(tmp_path, make_dataset):
    seqs, cfg, cache = _lightb_setup(tmp_path, make_dataset)
    base = _lightb_args(tmp_path, seqs, cfg, cache)
    for drop in ("--light-dets", "--carrier-config"):
        i = base.index(drop)
        with pytest.raises(SystemExit):
            main(base[:i] + base[i + 2:])
    with pytest.raises(SystemExit):              # fixed strides only
        main(_lightb_args(tmp_path, seqs, cfg, cache, schedules=("trigger",)))
    lcfg = tmp_path / "l.json"                   # a light (D10) config is not a lightb config
    lcfg.write_text(json.dumps({k: v for k, v in LIGHTB01.items() if k not in ("bg_tol", "fg_min")}
                               | {"carrier": "light"}))
    with pytest.raises(SystemExit):
        main(_lightb_args(tmp_path, seqs, lcfg, cache))
    with pytest.raises(SystemExit):              # and a lightb config is not a light config
        main(_light_args(tmp_path, seqs, cfg, cache))
    cfg.write_text(json.dumps(LIGHTB01 | {"fg_min": 1.5}))
    with pytest.raises(SystemExit):
        main(base)
    assert not (tmp_path / "runs").exists()


def test_lightb_runner_model_mismatch_before_any_job(tmp_path, make_dataset):
    seqs, cfg, cache = _lightb_setup(tmp_path, make_dataset, model="mobilenet_v3_large_320_fpn")
    with pytest.raises(Exception, match="model"):
        main(_lightb_args(tmp_path, seqs, cfg, cache))
    assert not (tmp_path / "runs").exists()


# ---- D16: --tracker sot ----
SOT01 = {"carrier": "sot", "model": "vit", "min_score": 0.0}
_SOT_DIR = Path(__file__).resolve().parents[1] / "data/models/sot"
needs_sot = pytest.mark.skipif(not (_SOT_DIR / "vittrack_2023sep.onnx").is_file(),
                               reason="data/models/sot model files absent")


def _sot_args(tmp_path, seqs, cfg, schedules=("stride12",), extra=()):
    return ["--data", str(tmp_path), "--dets", str(tmp_path), "--seqs", *seqs,
            "--tracker", "sot", "--schedules", *schedules, "--carrier-config", str(cfg),
            "--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "o.csv"),
            "--workers", "2", *extra]


@needs_sot
def test_sot_runner_smoke_meta_and_timing(tmp_path, make_dataset):
    import csv
    seqs = make_dataset(tmp_path, n_seq=1, n_frames=16)
    cfg = tmp_path / "sot.json"
    cfg.write_text(json.dumps(SOT01))
    assert main(_sot_args(tmp_path, seqs, cfg)) == 0
    with open(tmp_path / "o.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 12
    calls = {int(r["phase"]): int(r["calls"]) for r in rows}
    m = json.loads(meta_path(tmp_path / "o.csv").read_text())
    assert m["tracker"] == "sot"
    assert m["carrier_config_sha256"] == hashlib.sha256(cfg.read_bytes()).hexdigest()
    assert m["sot_model_sha256"] == {
        "vittrack_2023sep.onnx": "2990f0b7cd44d92afa48cd97db6de7be113fc1d9594fddb74e2725c10478e91d"}
    assert "light_dets_sha256" not in m
    from sdb.run_schedules import timing_path
    tm = json.loads(timing_path(tmp_path / "o.csv").read_text())
    assert tm["tracker"] == "sot" and len(tm["jobs"]) == 12
    for j in tm["jobs"]:
        assert j["sot_updates"] == 3 * 15                 # 3 tracks from frame 1, frames 2..16
        assert 0 <= j["sot_kept"] <= j["sot_updates"]
        # one init attempt per kept update and per detection at a call (3 per call frame)
        assert j["sot_inits"] + j["sot_init_failed"] == 3 * calls[j["phase"]] + j["sot_kept"]
    assert main(_sot_args(tmp_path, seqs, cfg) + ["--resume"]) == 0


@needs_sot
def test_sot_runner_argument_errors(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path, n_seq=1, n_frames=12)
    cfg = tmp_path / "sot.json"
    cfg.write_text(json.dumps(SOT01))
    base = _sot_args(tmp_path, seqs, cfg)
    i = base.index("--carrier-config")
    with pytest.raises(SystemExit):
        main(base[:i] + base[i + 2:])                     # needs --carrier-config
    with pytest.raises(SystemExit):
        main(_sot_args(tmp_path, seqs, cfg, extra=("--light-dets", str(tmp_path))))
    with pytest.raises(SystemExit):
        main(_sot_args(tmp_path, seqs, cfg, extra=("--flow-cache", str(tmp_path))))
    with pytest.raises(SystemExit):
        main(_sot_args(tmp_path, seqs, cfg, schedules=("trigger",)))   # fixed strides only
    cfg.write_text(json.dumps(SOT01 | {"min_score": 1.0}))
    with pytest.raises(SystemExit):
        main(base)
    cfg.write_text(json.dumps({"carrier": "lkb", "bg_tol": 1.0, "fg_min": 0.25}))
    with pytest.raises(SystemExit):                       # an lkb config is not a sot config
        main(base)
    assert not (tmp_path / "runs").exists()


def test_summarize_timing_copies_sot_counts():
    from sdb.run_schedules import summarize_timing
    out = summarize_timing({"sot_updates": 10, "sot_kept": 3, "sot_inits": 7, "sot_init_failed": 1}, 5)
    assert (out["sot_updates"], out["sot_kept"], out["sot_inits"], out["sot_init_failed"]) == (10, 3, 7, 1)
    assert "sot_updates" not in summarize_timing({}, 5)


# ---- D17: --tracker sotg ----
SOTG01 = {"carrier": "sotg", "model": "nano", "min_score": 0.0, "amb_iou": 0.3}


def _sotg_args(tmp_path, seqs, cfg, extra=()):
    a = _sot_args(tmp_path, seqs, cfg, extra=extra)
    a[a.index("sot")] = "sotg"
    return a


@needs_sot
def test_sotg_runner_smoke_meta_and_timing(tmp_path, make_dataset):
    import csv
    seqs = make_dataset(tmp_path, n_seq=1, n_frames=16)
    cfg = tmp_path / "sotg.json"
    cfg.write_text(json.dumps(SOTG01))
    assert main(_sotg_args(tmp_path, seqs, cfg)) == 0
    with open(tmp_path / "o.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 12
    calls = {int(r["phase"]): int(r["calls"]) for r in rows}
    m = json.loads(meta_path(tmp_path / "o.csv").read_text())
    assert m["tracker"] == "sotg"
    assert m["carrier_config_sha256"] == hashlib.sha256(cfg.read_bytes()).hexdigest()
    assert m["sot_model_sha256"] == {
        "nanotrack_backbone_sim.onnx": "530bdd0cd00f19afab79a863e71ba71e3312395a5dc9151af675082bdaaa2fc4",
        "nanotrack_head_sim.onnx": "0d8c0637be849f092cc7236cae02e55c8b9455ebe37ba50601d6115db4247cd9"}
    assert "light_dets_sha256" not in m
    from sdb.run_schedules import timing_path
    tm = json.loads(timing_path(tmp_path / "o.csv").read_text())
    assert tm["tracker"] == "sotg" and len(tm["jobs"]) == 12
    for j in tm["jobs"]:
        assert j["sot_updates"] == 3 * 15
        assert 0 <= j["sotg_ambiguous"] <= j["sot_updates"]
        assert (j["sot_inits"] + j["sot_init_failed"]
                == 3 * calls[j["phase"]] + j["sot_kept"] + j["sotg_ambiguous"])
    assert main(_sotg_args(tmp_path, seqs, cfg) + ["--resume"]) == 0


@needs_sot
def test_sotg_runner_argument_errors(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path, n_seq=1, n_frames=12)
    cfg = tmp_path / "sotg.json"
    cfg.write_text(json.dumps(SOTG01))
    base = _sotg_args(tmp_path, seqs, cfg)
    i = base.index("--carrier-config")
    with pytest.raises(SystemExit):
        main(base[:i] + base[i + 2:])                     # needs --carrier-config
    with pytest.raises(SystemExit):
        main(_sotg_args(tmp_path, seqs, cfg, extra=("--light-dets", str(tmp_path))))
    with pytest.raises(SystemExit):
        main(_sotg_args(tmp_path, seqs, cfg, extra=("--flow-cache", str(tmp_path))))
    j = base.index("stride12")
    with pytest.raises(SystemExit):
        main(base[:j] + ["trigger"] + base[j + 1:])       # fixed strides only
    cfg.write_text(json.dumps(SOTG01 | {"amb_iou": 1.0}))
    with pytest.raises(SystemExit):
        main(base)
    cfg.write_text(json.dumps(SOT01))
    with pytest.raises(SystemExit):                       # a sot config is not a sotg config
        main(base)
    assert not (tmp_path / "runs").exists()


def test_summarize_timing_copies_sotg_count():
    from sdb.run_schedules import summarize_timing
    out = summarize_timing({"sot_updates": 10, "sot_kept": 3, "sot_inits": 7, "sot_init_failed": 1,
                            "sotg_ambiguous": 4}, 5)
    assert out["sotg_ambiguous"] == 4 and out["sot_updates"] == 10
    assert "sotg_ambiguous" not in summarize_timing({}, 5)


# ---- D18: --tracker lights ----
LIGHTS01 = {"carrier": "lights", "light_model": "mobilenet_v3_large_fpn", "light_score": 0.5,
            "snap_iou": 0.5, "snap": "replace", "amb_iou": 0.3, "light_at": [6]}


def _lights_setup(tmp_path, make_dataset, **kw):
    seqs, _, cache = _light_setup(tmp_path, make_dataset, **kw)
    cfg = tmp_path / "lights.json"
    cfg.write_text(json.dumps(LIGHTS01))
    return seqs, cfg, cache


def _lights_args(tmp_path, seqs, cfg, cache, schedules=("stride12",)):
    a = _light_args(tmp_path, seqs, cfg, cache, schedules)
    a[a.index("light")] = "lights"
    return a


def test_lights_runner_smoke_meta_timing_and_fingerprint(tmp_path, make_dataset):
    import csv
    seqs, cfg, cache = _lights_setup(tmp_path, make_dataset)
    assert main(_lights_args(tmp_path, seqs, cfg, cache)) == 0
    with open(tmp_path / "o.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2 * 12 and "light_frames" not in rows[0]
    m = json.loads(meta_path(tmp_path / "o.csv").read_text())
    assert m["tracker"] == "lights"
    assert m["carrier_config_sha256"] == hashlib.sha256(cfg.read_bytes()).hexdigest()
    want = {q: hashlib.sha256((cache / f"{q}.npz").read_bytes()).hexdigest() for q in seqs}
    assert m["light_dets_sha256"] == want
    tm = json.loads((tmp_path / "o.csv.timing.json").read_text())
    assert tm["tracker"] == "lights" and len(tm["jobs"]) == 2 * 12
    for j in tm["jobs"]:   # 40 frames; calls on frame 1 and 1+p, 13+p, ...; the snap at since 6
        calls, since, n_due = {1} | set(range(1 + j["phase"], 41, 12)), 0, 0
        for t in range(1, 41):
            since = 0 if t in calls else since + 1
            n_due += t >= 2 and t not in calls and since == 6
        assert j["light_frames"] == n_due > 0 and 0 <= j["snap_vetoed"] <= j["snap_pairs"]
    fp = json.loads((tmp_path / "runs.state/fingerprint.json").read_text())
    assert fp["tracker"] == "lights" and fp["light_dets_sha256"] == want
    assert main(_lights_args(tmp_path, seqs, cfg, cache) + ["--resume"]) == 0


def test_lights_runner_argument_errors(tmp_path, make_dataset):
    seqs, cfg, cache = _lights_setup(tmp_path, make_dataset)
    base = _lights_args(tmp_path, seqs, cfg, cache)
    for drop in ("--light-dets", "--carrier-config"):
        i = base.index(drop)
        with pytest.raises(SystemExit):
            main(base[:i] + base[i + 2:])
    with pytest.raises(SystemExit):
        main(_lights_args(tmp_path, seqs, cfg, cache, schedules=("trigger",)))
    lcfg = tmp_path / "l.json"                   # a light (D10) config is not a lights config
    lcfg.write_text(json.dumps({k: v for k, v in LIGHTS01.items() if k != "light_at"} | {"carrier": "light"}))
    with pytest.raises(SystemExit):
        main(_lights_args(tmp_path, seqs, lcfg, cache))
    with pytest.raises(SystemExit):              # and a lights config is not a light config
        main(_light_args(tmp_path, seqs, cfg, cache))
    assert not (tmp_path / "runs").exists()


def test_lights_light_at_must_fit_every_requested_stride(tmp_path, make_dataset):
    seqs, cfg, cache = _lights_setup(tmp_path, make_dataset)
    late = tmp_path / "late.json"                # frame 9 after a call never comes at stride 8
    late.write_text(json.dumps(LIGHTS01 | {"light_at": [9]}))
    with pytest.raises(SystemExit):
        main(_lights_args(tmp_path, seqs, late, cache, schedules=("stride8",)))
    with pytest.raises(SystemExit):              # mixed: fits 12, not 8
        main(_lights_args(tmp_path, seqs, late, cache, schedules=("stride12", "stride8")))
    with pytest.raises(SystemExit):              # every frame is a call: no light frame exists
        main(_lights_args(tmp_path, seqs, cfg, cache, schedules=("every",)))
    assert not (tmp_path / "runs").exists()


def test_lights_runner_model_mismatch_before_any_job(tmp_path, make_dataset):
    seqs, cfg, cache = _lights_setup(tmp_path, make_dataset, model="mobilenet_v3_large_320_fpn")
    with pytest.raises(RuntimeError, match="model"):
        main(_lights_args(tmp_path, seqs, cfg, cache))


def test_summarize_timing_copies_light_frames():
    from sdb.run_schedules import summarize_timing
    assert summarize_timing({"light_frames": 7}, 5)["light_frames"] == 7
    assert "light_frames" not in summarize_timing({}, 5)


# ---- D19: stride4 ----
def test_phases_of_stride4_and_strides_unchanged():
    from sdb.run_schedules import STRIDES, phases_of
    assert phases_of("stride4") == [0, 1, 2, 3]
    assert phases_of("stride8") == list(range(8)) and phases_of("stride12") == list(range(12))
    assert phases_of("stride16") == list(range(16)) and phases_of("every") == [-1]
    assert STRIDES == {"stride4": 4, "stride8": 8, "stride12": 12, "stride16": 16}


def test_stride4_schedule_calls_frame_one_and_every_fourth_from_phase():
    from types import SimpleNamespace
    from sdb.track import stride_schedule
    for ph in range(4):
        sch = stride_schedule(4, ph)
        called = [f for f in range(1, 41) if sch(SimpleNamespace(frame=f))]
        assert called == [f for f in range(1, 41) if (f - 1) % 4 == ph]
    assert stride_schedule(4, 0)(SimpleNamespace(frame=1))


def test_stride4_lk_rows_phases_and_calls(tmp_path, make_dataset):
    import csv
    seqs = make_dataset(tmp_path, n_seq=1)
    out = tmp_path / "o.csv"
    assert main(["--data", str(tmp_path), "--dets", str(tmp_path), "--seqs", *seqs,
                 "--schedules", "stride4", "--runs", str(tmp_path / "runs"),
                 "--out", str(out), "--workers", "2"]) == 0
    rows = list(csv.DictReader(open(out, newline="")))
    assert [(r["schedule"], int(r["phase"])) for r in rows] == [("stride4", p) for p in range(4)]
    for r in rows:   # 40 frames: frame 1 (always called) and frames 1+p, 1+p+4, ... <= 40
        assert int(r["calls"]) == len({1} | set(range(1 + int(r["phase"]), 41, 4)))
    for p in range(4):
        assert (tmp_path / "runs" / f"stride4_p{p}" / f"{seqs[0]}.txt").exists()


def test_light_runner_stride4_supported(tmp_path, make_dataset):
    seqs, cfg, cache = _light_setup(tmp_path, make_dataset)
    assert main(_light_args(tmp_path, seqs, cfg, cache, schedules=("stride4",))) == 0


def test_stride4_still_rejects_trigger_with_carriers(tmp_path, make_dataset, capsys):
    seqs, cfg, cache = _light_setup(tmp_path, make_dataset)
    dummy = tmp_path / "trig.json"
    dummy.write_text("{}")
    with pytest.raises(SystemExit):
        main(_light_args(tmp_path, seqs, cfg, cache, schedules=("trigger",)) + ["--trigger-config", str(dummy)])
    assert "supports every/stride4/stride8/stride12/stride16 only" in capsys.readouterr().err


def _oracle_args(tmp_path, seqs, calls_path=None, schedules=("oracle12",)):
    a = ["--data", str(tmp_path), "--dets", str(tmp_path), "--seqs", *seqs,
         "--schedules", *schedules, "--runs", str(tmp_path / "runs"),
         "--out", str(tmp_path / "o.csv"), "--workers", "1"]
    return a + (["--oracle-calls", str(calls_path)] if calls_path else [])


def test_oracle_schedule_calls_exact_frames(tmp_path, make_dataset):
    import csv
    seqs = make_dataset(tmp_path, n_seq=1)
    cp = tmp_path / "calls.json"
    cp.write_text(json.dumps({"12": {"seq01": [1, 5, 20]}}))
    assert main(_oracle_args(tmp_path, seqs, cp)) == 0
    rows = list(csv.DictReader(open(tmp_path / "o.csv", newline="")))
    assert [(r["schedule"], r["phase"], r["seq"], r["calls"]) for r in rows] == [
        ("oracle12", "-1", "seq01", "3")]
    assert (tmp_path / "runs" / "oracle12" / "seq01.txt").exists()


def test_oracle_requires_calls_file(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path, n_seq=1)
    with pytest.raises(SystemExit) as e:
        main(_oracle_args(tmp_path, seqs))
    assert e.value.code == 2
    assert not (tmp_path / "o.csv").exists() and not (tmp_path / "runs").exists()


@pytest.mark.parametrize("tracker", ["kalman", "raft", "light", "lkv", "lkb", "sot"])
def test_oracle_requires_lk_tracker(tmp_path, make_dataset, tracker):
    seqs = make_dataset(tmp_path, n_seq=1)
    cp = tmp_path / "calls.json"
    cp.write_text(json.dumps({"12": {"seq01": [1, 5, 20]}}))
    with pytest.raises(SystemExit) as e:
        main(_oracle_args(tmp_path, seqs, cp) + ["--tracker", tracker])
    assert e.value.code == 2
    assert not (tmp_path / "o.csv").exists() and not (tmp_path / "runs").exists()


@pytest.mark.parametrize("calls", [{"12": {"other": [1, 5]}}, {"8": {"seq01": [1, 5]}},
                                   {"12": {"seq01": [5, 9]}}])
def test_oracle_missing_seq(tmp_path, make_dataset, calls):
    seqs = make_dataset(tmp_path, n_seq=1)
    cp = tmp_path / "calls.json"
    cp.write_text(json.dumps(calls))
    with pytest.raises(SystemExit) as e:
        main(_oracle_args(tmp_path, seqs, cp))
    assert e.value.code == 2
    assert not (tmp_path / "o.csv").exists() and not (tmp_path / "runs").exists()


def test_oracle_fingerprint_has_calls_sha(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path, n_seq=1)
    cp = tmp_path / "calls.json"
    cp.write_text(json.dumps({"12": {"seq01": [1, 13, 25, 37]}}))
    assert main(_oracle_args(tmp_path, seqs, cp)) == 0
    want = hashlib.sha256(cp.read_bytes()).hexdigest()
    assert json.loads(meta_path(tmp_path / "o.csv").read_text())["oracle_calls_sha256"] == want
    fp = json.loads((tmp_path / "runs.state/fingerprint.json").read_text())
    assert fp["oracle_calls_sha256"] == want
    cp.write_text(json.dumps({"12": {"seq01": [1, 13, 25]}}))   # changed file: no resume
    with pytest.raises(SystemExit) as e:
        main(_oracle_args(tmp_path, seqs, cp) + ["--resume"])
    assert e.value.code == 2


def test_no_oracle_keys_without_oracle(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path, n_seq=1)
    assert main(["--data", str(tmp_path), "--dets", str(tmp_path), "--seqs", *seqs,
                 "--schedules", "stride16", "--runs", str(tmp_path / "runs"),
                 "--out", str(tmp_path / "o.csv"), "--workers", "2"]) == 0
    assert "oracle_calls_sha256" not in json.loads(meta_path(tmp_path / "o.csv").read_text())
    assert "oracle_calls_sha256" not in json.loads(
        (tmp_path / "runs.state/fingerprint.json").read_text())


@pytest.mark.parametrize("calls", [[1, 5, 5], [1, 9, 5], [2, 5], [1, 5.5], [1, True], [1, "5"], [1, 41], [],
                                   [1, -3]])
def test_oracle_bad_call_list_rejected_up_front(tmp_path, make_dataset, calls):
    seqs = make_dataset(tmp_path, n_seq=1)       # 40 frames
    cp = tmp_path / "calls.json"
    cp.write_text(json.dumps({"12": {"seq01": calls}}))
    with pytest.raises(SystemExit) as e:
        main(_oracle_args(tmp_path, seqs, cp))
    assert e.value.code == 2
    assert not (tmp_path / "o.csv").exists() and not (tmp_path / "runs").exists()


def test_oracle_call_list_last_frame_may_be_n(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path, n_seq=1)
    cp = tmp_path / "calls.json"
    cp.write_text(json.dumps({"12": {"seq01": [1, 40]}}))
    assert main(_oracle_args(tmp_path, seqs, cp)) == 0


# --- D23: --det-score ---

def _runs_bytes(runs):
    return {p.relative_to(runs): p.read_bytes() for p in sorted(runs.rglob("*.txt"))}


def test_det_score_default_byte_identical_and_in_meta(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path, n_seq=1)
    base = ["--data", str(tmp_path), "--dets", str(tmp_path), "--seqs", *seqs,
            "--schedules", "every", "stride8", "--workers", "2"]
    assert main(base + ["--runs", str(tmp_path / "ra"), "--out", str(tmp_path / "a.csv")]) == 0
    assert main(base + ["--runs", str(tmp_path / "rb"), "--out", str(tmp_path / "b.csv"),
                        "--det-score", "0.5"]) == 0
    assert (tmp_path / "a.csv").read_bytes() == (tmp_path / "b.csv").read_bytes()
    assert _runs_bytes(tmp_path / "ra") == _runs_bytes(tmp_path / "rb")
    for n in ("a.csv", "b.csv"):
        assert json.loads(meta_path(tmp_path / n).read_text())["det_score"] == 0.5
    for r in ("ra", "rb"):
        assert json.loads((tmp_path / f"{r}.state/fingerprint.json").read_text())["det_score"] == 0.5


def test_det_score_high_fewer_tracks_meta_and_resume_refused(tmp_path, make_dataset):
    import numpy as np
    seqs = make_dataset(tmp_path, n_seq=1)
    d = dict(np.load(tmp_path / f"{seqs[0]}.npz"))
    d["scores"] = d["scores"].copy()
    d["scores"][::3] = 0.97
    np.savez(tmp_path / f"{seqs[0]}.npz", **d)
    lo = _stride_args(tmp_path, seqs, "lo.csv", schedules=("every",))
    assert main(lo) == 0
    lo_ids = {ln.split(",")[1] for ln in (tmp_path / "runs/every" / f"{seqs[0]}.txt").read_text().split()}
    hi = _stride_args(tmp_path, seqs, "hi.csv", schedules=("every",), extra=["--det-score", "0.95"])
    assert main(hi) == 0
    hi_ids = {ln.split(",")[1] for ln in (tmp_path / "runs/every" / f"{seqs[0]}.txt").read_text().split()}
    assert len(hi_ids) < len(lo_ids)
    assert json.loads(meta_path(tmp_path / "hi.csv").read_text())["det_score"] == 0.95
    assert json.loads((tmp_path / "runs.state/fingerprint.json").read_text())["det_score"] == 0.95
    with pytest.raises(SystemExit) as e:   # state made at 0.95; resuming at 0.5 is refused
        main(_stride_args(tmp_path, seqs, "x.csv", schedules=("every",), extra=["--resume"]))
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        main(_stride_args(tmp_path, seqs, "x.csv", schedules=("every",),
                          extra=["--resume", "--det-score", "0.6"]))
    assert e.value.code == 2
    assert main(_stride_args(tmp_path, seqs, "hi2.csv", schedules=("every",),
                             extra=["--resume", "--det-score", "0.95"])) == 0
    assert (tmp_path / "hi2.csv").read_bytes() == (tmp_path / "hi.csv").read_bytes()


def test_build_meta_det_score_always_written(tmp_path):
    (tmp_path / "a.npz").write_bytes(b"abc")
    assert build_meta([], tmp_path, ["a"], "")["det_score"] == 0.5
    assert build_meta([], tmp_path, ["a"], "", det_score=0.3)["det_score"] == 0.3


@pytest.mark.parametrize("bad", ["0", "-0.1", "1.5", "nan"])
def test_det_score_out_of_range_rejected(tmp_path, make_dataset, bad):
    seqs = make_dataset(tmp_path, n_seq=1)
    with pytest.raises(SystemExit) as e:
        main(_stride_args(tmp_path, seqs, extra=["--det-score", bad]))
    assert e.value.code == 2
    assert not (tmp_path / "runs").exists()


def test_det_score_other_than_default_rejected_for_kalman(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path, n_seq=1)
    with pytest.raises(SystemExit) as e:
        main(_stride_args(tmp_path, seqs, extra=["--tracker", "kalman", "--det-score", "0.6"]))
    assert e.value.code == 2


@pytest.mark.parametrize("sched", ["oracle8", "oracle12", "oracle16"])
@pytest.mark.parametrize("score", ["0.6", "0.3"])
def test_det_score_other_than_default_rejected_with_oracle(tmp_path, make_dataset, sched, score, capsys):
    """D23 (Task 1 review Minor 3): the oracle tables were made at DET_SCORE; other thresholds refused."""
    seqs = make_dataset(tmp_path, n_seq=1)
    cp = tmp_path / "calls.json"
    cp.write_text(json.dumps({k: {"seq01": [1, 5, 20]} for k in ("8", "12", "16")}))
    with pytest.raises(SystemExit) as e:
        main(_oracle_args(tmp_path, seqs, cp, schedules=("every", sched)) + ["--det-score", score])
    assert e.value.code == 2 and "--det-score" in capsys.readouterr().err
    assert not (tmp_path / "o.csv").exists() and not (tmp_path / "runs").exists()


def test_det_score_default_accepted_with_oracle(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path, n_seq=1)
    cp = tmp_path / "calls.json"
    cp.write_text(json.dumps({"12": {"seq01": [1, 5, 20]}}))
    assert main(_oracle_args(tmp_path, seqs, cp) + ["--det-score", "0.5"]) == 0
