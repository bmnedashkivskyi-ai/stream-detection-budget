import json
import subprocess
from pathlib import Path

import pytest

from sdb.run_schedules import meta_path

ROOT = Path(__file__).resolve().parent.parent
AB = ROOT / "scripts" / "ab_check.sh"


def _ab(*args):
    return subprocess.run(["bash", str(AB), *map(str, args)], capture_output=True, text=True)


def test_ab_check_identical_and_differing_csv(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("x\n1\n"); b.write_text("x\n1\n")
    assert _ab(a, b).returncode == 0
    b.write_text("x\n2\n")
    assert _ab(a, b).returncode == 3


def test_ab_check_run_dirs(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("x\n"); b.write_text("x\n")
    da, db = tmp_path / "A", tmp_path / "B"
    for d in (da, db):
        d.mkdir(); (d / "s.txt").write_text("1,2,3\n")
    (tmp_path / "A.log").write_text("1s")
    (da / "t.log").write_text("1s"); (db / "t.log").write_text("2s")
    assert _ab(a, b, da, db).returncode == 0          # logs ignored
    (db / "s.txt").write_text("1,2,4\n")
    assert _ab(a, b, da, db).returncode == 3          # tracker file differs
    (db / "s.txt").write_text("1,2,3\n"); (db / "extra.txt").write_text("")
    assert _ab(a, b, da, db).returncode == 3          # extra file


def test_ab_check_stops_set_e_script(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("1"); b.write_text("2")
    r = subprocess.run(["bash", "-c", f"set -e; bash {AB} {a} {b}; echo AFTER"],
                       capture_output=True, text=True)
    assert r.returncode == 3 and "AFTER" not in r.stdout


def test_scripts_use_ab_check_not_bare_cmp():
    for n in ("d1", "d2"):
        t = (ROOT / "scripts" / f"{n}_attempt.sh").read_text()
        assert "ab_check.sh" in t and "cmp " not in t


@pytest.mark.parametrize("tracker", ["lk", "kalman"])
def test_baseline_curve_writes_meta(tmp_path, make_dataset, tracker):
    import csv
    from sdb.baseline_curve import main
    seqs = make_dataset(tmp_path)
    out = tmp_path / "o.csv"
    meta_path(out).write_text("stale")
    assert main(["--data", str(tmp_path), "--dets", str(tmp_path), "--seqs", *seqs,
                 "--tracker", tracker, "--strides", "2", "--runs", str(tmp_path / "runs"),
                 "--out", str(out)]) == 0
    m = json.loads(meta_path(out).read_text())
    assert m["tracker"] == tracker and set(m["dets_sha256"]) == set(seqs)
    assert m["argv"][0] == "baseline_curve" and m["config_sha256"] is None
    with open(out, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3 and rows[-1]["seq"] == "COMBINED_SEQ"


def _cfg(tmp_path, tau, dev):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"rule": "frac_low_conf_app_unc", "tau": tau, "phi": 0.25,
                             "c_max": 4, "budget": 16, "min_gap": 0,
                             "embed_model": "resnet18_imagenet1k_v1", "embed_device": dev}))
    return p


def test_parse_null_tau_only_when_allowed(tmp_path):
    from sdb.trigger import parse_trigger_config
    p = _cfg(tmp_path, None, "cpu")
    with pytest.raises(ValueError, match="tau"):
        parse_trigger_config(p)
    params, _ = parse_trigger_config(p, allow_null_tau=True)
    assert params["embed_device"] == "cpu" and params["tau"] is None


def test_calibrate_device_from_config(tmp_path):
    from sdb.calibrate_tau import resolve_embed_device
    assert resolve_embed_device(_cfg(tmp_path, None, "cpu"), None) == "cpu"
    assert resolve_embed_device(_cfg(tmp_path, 0.5, "cuda"), None) == "cuda"
    assert resolve_embed_device(None, "cpu") == "cpu"
    assert resolve_embed_device(None, None) == "cuda"


def test_calibrate_rejects_both_device_sources(tmp_path):
    from sdb.calibrate_tau import main
    with pytest.raises(SystemExit):
        main(["--data", ".", "--dets", ".", "--seqs", "a", "--tracker", "kalman", "--q", "20",
              "--trigger-config", str(_cfg(tmp_path, None, "cpu")), "--embed-device", "cpu"])


def test_embedder_cpu_sets_threads():
    import torch
    from sdb.appearance import CPU_THREADS, Embedder
    Embedder(device="cpu")
    assert CPU_THREADS == 4 and torch.get_num_threads() == 4
