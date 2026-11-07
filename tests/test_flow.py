import json
import subprocess
import sys

import numpy as np
import pytest

from sdb import flow


def _write(d, seq, arr):
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"{seq}.npy", arr.astype(np.float16))


def test_compare_identical_passes(tmp_path):
    a = np.random.default_rng(0).normal(size=(3, 2, 8, 8))
    _write(tmp_path / "A", "s", a)
    _write(tmp_path / "B", "s", a)
    res = flow.compare_dirs(tmp_path / "A", tmp_path / "B", ["s"])
    assert res == [("s", 0.0, True)]


def test_compare_one_value_off_fails(tmp_path):
    a = np.zeros((3, 2, 8, 8))
    b = a.copy()
    b[1, 0, 3, 3] = 0.02
    _write(tmp_path / "A", "s", a)
    _write(tmp_path / "B", "s", b)
    (seq, m, ok), = flow.compare_dirs(tmp_path / "A", tmp_path / "B", ["s"])
    assert not ok and m == pytest.approx(0.02, abs=1e-3)


def test_compare_cli_exit_codes(tmp_path):
    a = np.zeros((3, 2, 8, 8))
    b = a.copy()
    b[0, 0, 0, 0] = 0.02
    _write(tmp_path / "A", "s", a)
    _write(tmp_path / "B", "s", a)
    _write(tmp_path / "C", "s", b)
    cmd = [sys.executable, "-m", "sdb.flow", "compare"]
    assert subprocess.run(cmd + [str(tmp_path / "A"), str(tmp_path / "B"), "--seqs", "s"]).returncode == 0
    assert subprocess.run(cmd + [str(tmp_path / "A"), str(tmp_path / "C"), "--seqs", "s"]).returncode == 1


def test_compare_shape_mismatch_or_missing_fails(tmp_path):
    _write(tmp_path / "A", "s", np.zeros((3, 2, 8, 8)))
    _write(tmp_path / "B", "s", np.zeros((2, 2, 8, 8)))
    assert not flow.compare_dirs(tmp_path / "A", tmp_path / "B", ["s"])[0][2]
    assert not flow.compare_dirs(tmp_path / "A", tmp_path / "B", ["nope"])[0][2]


def test_cache_dir_name():
    assert flow.cache_dir_name(0.5, 12) == "s0.5_u12"
    assert flow.cache_dir_name(1.0, 6) == "s1.0_u6"
