import hashlib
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
    cfg.write_text(json.dumps({"rule": "frac_low_conf", "tau": None, "phi": 0.25,
                               "c_max": 4, "budget": 16}))
    out = tmp_path / "o.csv"
    out.write_text("stale")
    meta_path(out).write_text("stale")
    with pytest.raises(ValueError):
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
