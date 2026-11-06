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


# ---- D5: G-0013, proxy-s8, validity --budget ----
def s8_rows(n_seq=25, d=None, extra=True, calls=3, frames=40, seed=0):
    """Rows for every, stride8 (0..7), stride12 (0..11), trigger; d[i] = T - mean S8."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_seq):
        seq = f"dancetrack{i:04d}"
        def row(s, p, h, c=1):
            return dict(schedule=s, phase=p, seq=seq, calls=c, frames=frames, HOTA=h,
                        DetA=0, AssA=0, MOTA=0, IDF1=0, IDSW=0, config_sha256="")
        s8 = rng.uniform(10, 30, size=8)
        rows += [row("stride8", p, float(s8[p])) for p in range(8)]
        T = float(np.mean(s8)) + (d[i] if d is not None else 0.5)
        rows.append(row("trigger", -1, T, calls))
        if extra:
            rows.append(row("every", -1, 50.0))
            rows += [row("stride12", p, 5.0) for p in range(12)]
    return rows


def test_gate_s8_known_values(tmp_path):
    rng = np.random.default_rng(7)
    d = rng.normal(-0.3, 1.5, size=25)
    rows = s8_rows(d=d)
    p = write(tmp_path / "a.csv", rows)
    seqs = sorted({r["seq"] for r in rows})
    S8 = {s: np.mean([r["HOTA"] for r in rows if r["seq"] == s and r["schedule"] == "stride8"])
          for s in seqs}
    T = {r["seq"]: r["HOTA"] for r in rows if r["schedule"] == "trigger"}
    dd = np.array([T[s] - S8[s] for s in seqs])
    idx = np.random.default_rng(20261106).integers(0, 25, size=(10000, 25))
    want = np.percentile(dd[idx].mean(axis=1), 2.5)
    assert compute("G-0013", [p])[0] == want
    ps = compute("proxy-s8", [p])
    assert len(ps) == 1
    assert ps[0] == pytest.approx(np.mean([T[s] for s in seqs]) - np.mean([S8[s] for s in seqs]))
    # every and stride12 rows are ignored
    p2 = write(tmp_path / "b.csv", s8_rows(d=d, extra=False))
    assert compute("G-0013", [p2])[0] == want


def test_gate_s8_malformed(tmp_path):
    def val(rows, mode="G-0013", name="m.csv"):
        return compute(mode, [write(tmp_path / name, rows)])[0]
    assert val(s8_rows()) != BAD
    assert val(s8_rows(n_seq=24)) == BAD and val(s8_rows(n_seq=26)) == BAD
    assert val(s8_rows(n_seq=3), "G-0013") == BAD
    assert val(s8_rows(n_seq=3), "proxy-s8") != BAD
    for mode, n in (("G-0013", 25), ("proxy-s8", 3)):
        rows = s8_rows(n_seq=n)
        miss = [r for r in rows if not (r["schedule"] == "stride8" and r["phase"] == 5
                                         and r["seq"] == "dancetrack0001")]
        assert val(miss, mode) == BAD
        assert val(rows + [rows[0]], mode) == BAD       # duplicate stride8 row
        trig = [r for r in rows if r["schedule"] == "trigger"]
        assert val(rows + [trig[0]], mode) == BAD       # duplicate trigger row
        no_trig = [r for r in rows if not (r["schedule"] == "trigger" and r["seq"] == "dancetrack0002")]
        assert val(no_trig, mode) == BAD
    assert compute("proxy-s8", [write(tmp_path / "e.csv", [])]) == [BAD]


def test_gate_s8_cap_12(tmp_path):
    # frames 40 -> cap 1 + 39 // 12 = 4
    assert compute("G-0013", [write(tmp_path / "a.csv", s8_rows(calls=4))])[0] != BAD
    assert compute("G-0013", [write(tmp_path / "b.csv", s8_rows(calls=5))])[0] == BAD
    rows = s8_rows(calls=4)
    [r for r in rows if r["schedule"] == "trigger"][7]["calls"] = 5
    assert compute("G-0013", [write(tmp_path / "c.csv", rows)])[0] == BAD


def test_old_modes_reject_stride8_rows_and_read_k16(tmp_path):
    rows = make_rows() + s8_rows(n_seq=1)[:1]          # one stride8 row
    for m in ("G-0001", "G-0002", "G-0003"):
        assert compute(m, [write(tmp_path / "a.csv", rows)])[0] == BAD
    assert compute("proxy", [write(tmp_path / "b.csv", rows)]) == [BAD, BAD]
    # and new modes reject stride16 rows
    assert compute("G-0013", [write(tmp_path / "c.csv", make_rows())])[0] == BAD


def test_validity_budget(tmp_path):
    rows = vrows()  # frames=100: cap16 = 7, cap12 = 9
    for r in rows:
        if r["schedule"] == "trigger":
            r["calls"] = 9
    assert any("cap" in v for v in viol(tmp_path, rows))
    p = write(tmp_path / "w.csv", rows)
    assert validity_violations([p], SHA, None, budget=12) == []
    for r in rows:
        if r["schedule"] == "trigger":
            r["calls"] = 10
    assert any("cap" in v for v in validity_violations(
        [write(tmp_path / "x.csv", rows)], SHA, None, budget=12))


def test_cli_g0013_and_proxy_s8(tmp_path, capsys):
    p = write(tmp_path / "a.csv", s8_rows())
    assert main(["G-0013", str(p)]) == 0
    assert float(capsys.readouterr().out.strip().splitlines()[-1]) == pytest.approx(0.5)
    assert main(["proxy-s8", str(p)]) == 0
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last.startswith("proxy_s8_diff ") and float(last.split()[1]) == pytest.approx(0.5)
    assert main(["validity", str(p), "--sha", ""]) == 0
    with pytest.raises(SystemExit) as e:
        main(["G-0013", str(p), str(p)])
    assert e.value.code == 2


def test_g0014_equals_g0013(tmp_path):
    d = np.random.default_rng(3).normal(-0.2, 1.5, size=25)
    p = write(tmp_path / "a.csv", s8_rows(d=d))
    assert compute("G-0014", [p]) == compute("G-0013", [p])
    assert compute("G-0014", [p])[0] != BAD
    assert compute("G-0014", [write(tmp_path / "b.csv", s8_rows(n_seq=3))])[0] == BAD


def test_g0015_equals_g0013(tmp_path):
    rng = np.random.default_rng(3)
    p = write(tmp_path / "a.csv", s8_rows(d=rng.normal(-0.2, 1.5, size=25)))
    assert compute("G-0015", [p]) == compute("G-0013", [p]) != [BAD]
    assert compute("G-0015", [write(tmp_path / "b.csv", s8_rows(n_seq=24))]) == [BAD]
