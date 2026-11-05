import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sdb.gate_stats import BAD, compute

FIELDS = ["schedule", "phase", "seq", "calls", "frames", "HOTA", "DetA", "AssA",
          "MOTA", "IDF1", "IDSW", "config_sha256"]


def make_rows(n_seq=25, T=21.5, S=20.0, E=24.0, n_phase=16, sched=("every", "stride16", "trigger")):
    rows = []
    for i in range(n_seq):
        seq = f"dancetrack{i:04d}"
        def row(s, p, h):
            return dict(schedule=s, phase=p, seq=seq, calls=1, frames=100, HOTA=h,
                        DetA=0, AssA=0, MOTA=0, IDF1=0, IDSW=0, config_sha256="")
        if "every" in sched:
            rows.append(row("every", -1, E))
        if "stride16" in sched:
            rows += [row("stride16", p, S) for p in range(n_phase)]
        if "trigger" in sched:
            rows.append(row("trigger", -1, T))
    return rows


def write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return path


def test_known_values(tmp_path):
    p = write(tmp_path / "a.csv", make_rows())
    assert compute("G-0001", [p])[0] == pytest.approx(0.075)
    assert compute("G-0002", [p])[0] == pytest.approx(-2.5)
    assert compute("G-0003", [p])[0] == pytest.approx(1.5)  # constant d -> every resample mean = 1.5


def test_bootstrap_exact_call(tmp_path):
    rows = make_rows()
    rng = np.random.default_rng(1)
    S = {}
    for r in rows:
        if r["schedule"] == "trigger":
            r["HOTA"] = float(rng.uniform(15, 30))
    p = write(tmp_path / "a.csv", rows)
    seqs = sorted({r["seq"] for r in rows})
    T = {r["seq"]: r["HOTA"] for r in rows if r["schedule"] == "trigger"}
    d = np.array([T[s] - 20.0 for s in seqs])
    idx = np.random.default_rng(20261105).integers(0, 25, size=(10000, 25))
    want = np.percentile(d[idx].mean(axis=1), 2.5)
    assert compute("G-0003", [p])[0] == want


def test_phase_mean_used(tmp_path):
    rows = make_rows()
    for r in rows:
        if r["schedule"] == "stride16":
            r["HOTA"] = float(r["phase"])  # mean 7.5
    p = write(tmp_path / "a.csv", rows)
    assert compute("G-0002", [p])[0] == pytest.approx(21.5 - 24)
    assert compute("G-0001", [p])[0] == pytest.approx((21.5 - 7.5) / 7.5)


def test_24_seqs_malformed(tmp_path):
    p = write(tmp_path / "a.csv", make_rows(n_seq=24))
    for m in ("G-0001", "G-0002", "G-0003"):
        assert compute(m, [p])[0] == BAD == -1000000000.0


def test_15_phases_malformed(tmp_path):
    rows = make_rows()
    rows = [r for r in rows if not (r["seq"] == "dancetrack0003" and r["schedule"] == "stride16"
                                    and r["phase"] == 7)]
    p = write(tmp_path / "a.csv", rows)
    assert compute("G-0001", [p])[0] == BAD


def test_duplicate_and_bad_phase_malformed(tmp_path):
    rows = make_rows()
    p = write(tmp_path / "a.csv", rows + [rows[0]])
    assert compute("G-0002", [p])[0] == BAD
    rows = make_rows()
    for r in rows:
        if r["schedule"] == "stride16" and r["phase"] == 15 and r["seq"] == "dancetrack0000":
            r["phase"] = 16
    assert compute("G-0002", [write(tmp_path / "b.csv", rows)])[0] == BAD


def test_missing_column_and_nan_malformed(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("schedule,phase,seq\nevery,-1,x\n")
    assert compute("G-0001", [p])[0] == BAD
    rows = make_rows()
    rows[0]["HOTA"] = "nan"
    assert compute("G-0001", [write(tmp_path / "b.csv", rows)])[0] == BAD


def test_concat_files(tmp_path):
    a = write(tmp_path / "a.csv", make_rows(sched=("every", "stride16")))
    b = write(tmp_path / "b.csv", make_rows(sched=("trigger",)))
    assert compute("G-0002", [a, b])[0] == pytest.approx(-2.5)
    assert compute("G-0002", [a])[0] == BAD


def test_proxy(tmp_path):
    p = write(tmp_path / "a.csv", make_rows(n_seq=5))
    v = compute("proxy", [p])
    assert v[0] == pytest.approx(-2.5) and v[1] == pytest.approx(0.075)
    assert compute("G-0001", [p])[0] == BAD
    bad = make_rows(n_seq=5, n_phase=15)
    assert compute("proxy", [write(tmp_path / "b.csv", bad)]) == [BAD, BAD]


def test_cli_prints_repr_last(tmp_path):
    p = write(tmp_path / "a.csv", make_rows())
    out = subprocess.run([sys.executable, "-m", "sdb.gate_stats", "G-0002", str(p)],
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()
    assert out[-1] == repr(float(24.0 * 0 + 21.5 - 24.0))
    p2 = write(tmp_path / "b.csv", make_rows(n_seq=5))
    out = subprocess.run([sys.executable, "-m", "sdb.gate_stats", "proxy", str(p2)],
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()
    assert out[0].startswith("proxy_every_margin ") and out[1].startswith("proxy_rel_gain ")
