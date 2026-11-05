import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sdb.gate_stats import BAD, compute, main, validity_violations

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
    assert out[-1] == repr(float(21.5 - 24.0))
    p2 = write(tmp_path / "b.csv", make_rows(n_seq=5))
    out = subprocess.run([sys.executable, "-m", "sdb.gate_stats", "proxy", str(p2)],
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()
    assert out[0].startswith("proxy_every_margin ") and out[1].startswith("proxy_rel_gain ")


SHA = "ab" * 32


def vrows(n_seq=3, calls=5):
    rows = make_rows(n_seq=n_seq)
    for r in rows:
        r["calls"] = calls
        r["config_sha256"] = SHA if r["schedule"] == "trigger" else ""
    return rows


def viol(tmp_path, rows, sha=SHA, expect=None, name="v.csv"):
    return validity_violations([write(tmp_path / name, rows)], sha, expect)


def test_validity_clean(tmp_path):
    assert viol(tmp_path, vrows()) == []
    assert viol(tmp_path, vrows(), expect=["dancetrack0000", "dancetrack0001", "dancetrack0002"]) == []


def test_validity_frames_differ(tmp_path):
    rows = vrows()
    rows[3]["frames"] = 101
    assert any("frames" in v for v in viol(tmp_path, rows))


def test_validity_cap(tmp_path):
    rows = vrows()  # frames=100 -> cap 1 + 99//16 = 7
    for r in rows:
        if r["schedule"] == "trigger" and r["seq"] == "dancetrack0001":
            r["calls"] = 8
    v = viol(tmp_path, rows)
    assert any("calls" in x and "dancetrack0001" in x for x in v)
    for r in rows:
        if r["schedule"] == "trigger":
            r["calls"] = 7
    assert viol(tmp_path, rows) == []


def test_validity_sha(tmp_path):
    assert any("sha" in v for v in viol(tmp_path, vrows(), sha="cd" * 32))
    rows = vrows()
    for r in rows:
        if r["schedule"] == "trigger" and r["seq"] == "dancetrack0002":
            r["config_sha256"] = ""
    assert any("sha" in v for v in viol(tmp_path, rows))
    rows = vrows()
    for r in rows:
        if r["schedule"] == "trigger" and r["seq"] == "dancetrack0002":
            r["config_sha256"] = "ef" * 32
    assert any("sha" in v for v in viol(tmp_path, rows))
    rows = vrows()
    rows[0]["config_sha256"] = SHA  # an every row must have it empty
    assert any("sha" in v for v in viol(tmp_path, rows))


def test_validity_expect_seqs(tmp_path):
    v = viol(tmp_path, vrows(), expect=["dancetrack0000", "dancetrack0001"])
    assert any("sequences" in x for x in v)
    v = viol(tmp_path, vrows(n_seq=2), expect=["dancetrack0000", "dancetrack0001", "dancetrack0002"])
    assert any("sequences" in x for x in v)


def test_validity_duplicate(tmp_path):
    rows = vrows()
    assert any("duplicate" in v for v in viol(tmp_path, rows + [rows[5]]))


def test_validity_concat_and_cli(tmp_path, capsys):
    rows = vrows()
    a = write(tmp_path / "a.csv", [r for r in rows if r["schedule"] != "trigger"])
    b = write(tmp_path / "b.csv", [r for r in rows if r["schedule"] == "trigger"])
    assert main(["validity", str(a), str(b), "--sha", SHA]) == 0
    assert capsys.readouterr().out.strip() == "validity ok"
    assert main(["validity", str(a), str(b), "--sha", "cd" * 32]) == 1
    assert "sha" in capsys.readouterr().out


def test_gate_modes_single_csv(tmp_path):
    p = write(tmp_path / "a.csv", make_rows())
    for m in ("G-0001", "G-0002", "G-0003"):
        with pytest.raises(SystemExit) as e:
            main([m, str(p), str(p)])
        assert e.value.code == 2
    assert main(["proxy", str(p), str(p)]) == 0
