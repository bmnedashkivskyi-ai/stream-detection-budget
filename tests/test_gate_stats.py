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


# ---- D8: G-0016 and proxy-d8 ----
def _d8_rows(n_seq=25, T=20.5, S8=20.0, extra=True, seq_fmt="dancetrack{:04d}"):
    r12, r8 = [], []
    for i in range(n_seq):
        seq = seq_fmt.format(i)
        def row(s, p, h):
            return dict(schedule=s, phase=p, seq=seq, calls=1, frames=100, HOTA=h,
                        DetA=0, AssA=0, MOTA=0, IDF1=0, IDSW=0, config_sha256="")
        r12 += [row("stride12", p, T + 0.1 * i + (0.5 if p % 2 else -0.5)) for p in range(12)]
        r8 += [row("stride8", p, S8 + 0.05 * i + (0.3 if p % 2 else -0.3)) for p in range(8)]
        if extra:
            r12 += [row("stride8", p, 1.0) for p in range(8)] + [row("every", -1, 99.0)]
            r8 += [row("stride12", p, 1.0) for p in range(12)] + [row("every", -1, 99.0)]
    return r12, r8


def _expected_ci(r12, r8):
    seqs = sorted({r["seq"] for r in r12})
    T = [np.mean([r["HOTA"] for r in r12 if r["seq"] == s and r["schedule"] == "stride12"]) for s in seqs]
    S = [np.mean([r["HOTA"] for r in r8 if r["seq"] == s and r["schedule"] == "stride8"]) for s in seqs]
    d = np.array(T) - np.array(S)
    n = len(seqs)
    idx = np.random.default_rng(20261107).integers(0, n, size=(10000, n))
    return float(np.percentile(d[idx].mean(axis=1), 2.5))


def test_g0016_equals_formula_other_schedules_ignored(tmp_path):
    r12, r8 = _d8_rows()
    a, b = write(tmp_path / "a.csv", r12), write(tmp_path / "b.csv", r8)
    v = compute("G-0016", [a, b])
    assert v == [_expected_ci(r12, r8)]
    r12n, r8n = _d8_rows(extra=False)
    assert compute("G-0016", [write(tmp_path / "c.csv", r12n), write(tmp_path / "d.csv", r8n)]) == v


def test_g0016_bad_when_phase_or_sequence_missing(tmp_path):
    r12, r8 = _d8_rows()
    miss_phase = [r for r in r12 if not (r["schedule"] == "stride12" and r["phase"] == 11
                                         and r["seq"] == "dancetrack0003")]
    assert compute("G-0016", [write(tmp_path / "a.csv", miss_phase), write(tmp_path / "b.csv", r8)]) == [BAD]
    miss_seq = [r for r in r8 if r["seq"] != "dancetrack0007"]
    assert compute("G-0016", [write(tmp_path / "c.csv", r12), write(tmp_path / "d.csv", miss_seq)]) == [BAD]
    short8 = [r for r in r8 if not (r["schedule"] == "stride8" and r["phase"] == 7
                                    and r["seq"] == "dancetrack0001")]
    assert compute("G-0016", [write(tmp_path / "e.csv", r12), write(tmp_path / "f.csv", short8)]) == [BAD]
    dup = r12 + [r12[0]]
    assert compute("G-0016", [write(tmp_path / "g.csv", dup), write(tmp_path / "h.csv", r8)]) == [BAD]
    r12f, r8f = _d8_rows(n_seq=24)
    assert compute("G-0016", [write(tmp_path / "i.csv", r12f), write(tmp_path / "j.csv", r8f)]) == [BAD]


def test_proxy_d8_any_seq_count(tmp_path):
    r12, r8 = _d8_rows(n_seq=5)
    a, b = write(tmp_path / "att.csv", r12), write(tmp_path / "base.csv", r8)
    mean, lo = compute("proxy-d8", [b, a])      # BASE first, ATTEMPT second
    assert lo == _expected_ci(r12, r8)
    assert mean == pytest.approx(np.mean([r["HOTA"] for r in r12 if r["schedule"] == "stride12"])
                                 - np.mean([r["HOTA"] for r in r8 if r["schedule"] == "stride8"]))
    r12n, r8n = _d8_rows(n_seq=5, extra=False)
    assert compute("proxy-d8", [write(tmp_path / "x.csv", r12n), write(tmp_path / "y.csv", r8n)]) == [BAD, BAD]
    # (files given as ATTEMPT BASE: the "base" has no stride8 rows)


def test_cli_d8_modes(tmp_path, capsys):
    r12, r8 = _d8_rows()
    a, b = write(tmp_path / "a.csv", r12), write(tmp_path / "b.csv", r8)
    assert main(["G-0016", str(a), str(b)]) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1] == repr(_expected_ci(r12, r8))
    assert main(["proxy-d8", str(b), str(a)]) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1].startswith("proxy_d8_ci_lower ")
    with pytest.raises(SystemExit):
        main(["G-0016", str(a)])


# ---- D9: G-0017 (same statistic as G-0016, light carrier file first) ----
def test_g0017_equals_formula_and_g0016(tmp_path):
    r12, r8 = _d8_rows()
    a, b = write(tmp_path / "a.csv", r12), write(tmp_path / "b.csv", r8)
    assert compute("G-0017", [a, b]) == [_expected_ci(r12, r8)] == compute("G-0016", [a, b])


def test_g0017_bad_when_phase_or_sequence_missing_and_cli(tmp_path, capsys):
    r12, r8 = _d8_rows()
    miss_phase = [r for r in r12 if not (r["schedule"] == "stride12" and r["phase"] == 11
                                         and r["seq"] == "dancetrack0003")]
    assert compute("G-0017", [write(tmp_path / "a.csv", miss_phase), write(tmp_path / "b.csv", r8)]) == [BAD]
    miss_seq = [r for r in r8 if r["seq"] != "dancetrack0007"]
    assert compute("G-0017", [write(tmp_path / "c.csv", r12), write(tmp_path / "d.csv", miss_seq)]) == [BAD]
    a, b = write(tmp_path / "e.csv", r12), write(tmp_path / "f.csv", r8)
    assert main(["G-0017", str(a), str(b)]) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1] == repr(_expected_ci(r12, r8))
    with pytest.raises(SystemExit):
        main(["G-0017", str(a)])


# ---- D10: proxy-d10, G-0018, G-0019 ----
from scipy import stats as _st  # noqa: E402


def _d10_rows(h12, h8, i12, i8, seqs=None, extra=True):
    """Per-sequence constant HOTA/IDSW over phases (so phase means are the given values)."""
    seqs = seqs or [f"v_{k:03d}" for k in range(len(h12))]
    r12, r8 = [], []
    for q, a, b, c, d in zip(seqs, h12, h8, i12, i8):
        def row(s, p, h, i):
            return dict(schedule=s, phase=p, seq=q, calls=1, frames=100, HOTA=h,
                        DetA=0, AssA=0, MOTA=0, IDF1=0, IDSW=i, config_sha256="")
        r12 += [row("stride12", p, a + (1 if p % 2 else -1), c + (2 if p % 2 else -2)) for p in range(12)]
        r8 += [row("stride8", p, b + (1 if p % 2 else -1), d + (2 if p % 2 else -2)) for p in range(8)]
        if extra:   # other schedules and the wrong-schedule rows must not enter
            r12 += [row("stride8", p, 1.0, 999) for p in range(8)] + [row("every", -1, 99.0, 999)]
            r8 += [row("stride12", p, 1.0, 999) for p in range(12)]
    return r12, r8


def _boot(d, seed=20261110):
    n = len(d)
    idx = np.random.default_rng(seed).integers(0, n, size=(10000, n))
    return float(np.percentile(d[idx].mean(axis=1), 2.5))


def _vals(n=12, dh=0.5, di=-1.0, seed=1):
    rng = np.random.default_rng(seed)
    h8 = rng.uniform(30, 60, n)
    h12 = h8 + dh + rng.normal(0, 1.0, n)
    i8 = rng.uniform(10, 50, n).round()
    i12 = i8 + di + rng.normal(0, 3.0, n).round()
    return h12, h8, i12, i8


def _expected_d10(h12, h8, i12, i8):
    d = np.asarray(h12) - np.asarray(h8)
    n = len(d)
    boot = _boot(d)
    t = float(d.mean() - _st.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n))
    loos = [_boot(np.delete(d, k)) for k in range(n)]
    k = int(np.argmin(loos))
    idsw = float(np.mean(np.asarray(i12) - np.asarray(i8)))
    return boot, t, loos[k], k, idsw


def _d10_files(tmp_path, vals, tag="", **kw):
    r12, r8 = _d10_rows(*vals, **kw)
    return write(tmp_path / f"base{tag}.csv", r8), write(tmp_path / f"att{tag}.csv", r12)


def test_proxy_d10_statistics_equal_formulas(tmp_path):
    vals = _vals()
    base, att = _d10_files(tmp_path, vals)
    boot, t, loo, k, idsw = _expected_d10(*vals)
    got = compute("proxy-d10", [base, att])
    assert got[0] == pytest.approx(boot, abs=1e-9) and got[1] == pytest.approx(t, abs=1e-9)
    assert got[2] == pytest.approx(loo, abs=1e-9) and got[3] == pytest.approx(idsw)


def test_proxy_d10_cli_prints_four_stats_and_pin_ok_last(tmp_path, capsys):
    vals = _vals()
    base, att = _d10_files(tmp_path, vals)
    boot, t, loo, k, idsw = _expected_d10(*vals)
    assert main(["proxy-d10", str(base), str(att)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[-1] == f"pin_ok {boot > -1 and t > -1 and loo > -1 and idsw <= 0}"
    assert float(lines[0].split()[1]) == pytest.approx(boot, abs=1e-9) and lines[0].startswith("proxy_d10_boot_lower ")
    assert float(lines[1].split()[1]) == pytest.approx(t, abs=1e-9) and lines[1].startswith("proxy_d10_t_lower ")
    name, v, seq = lines[2].split()
    assert name == "proxy_d10_loo_min_lower" and float(v) == pytest.approx(loo, abs=1e-9)
    assert seq == sorted(f"v_{q:03d}" for q in range(12))[k]
    assert lines[3].startswith("proxy_d10_idsw_diff ") and float(lines[3].split()[1]) == pytest.approx(idsw)
    assert len(lines) == 5


def _d10_vals_from_d(d):
    """(h12, h8, i12, i8) with the given per-sequence HOTA differences and IDSW difference -1."""
    d = np.asarray(d, float)
    h8 = np.full(len(d), 40.0)
    return h8 + d, h8, np.full(len(d), 9.0), np.full(len(d), 10.0)


def _pin(tmp_path, vals, tag=""):
    base, att = _d10_files(tmp_path, vals, tag)
    return main(["proxy-d10", str(base), str(att)])


def _last(capsys):
    return capsys.readouterr().out.strip().splitlines()[-1]


def test_proxy_d10_pin_ok_true_when_all_hold(tmp_path, capsys):
    vals = _vals(n=20, dh=2.0, di=-3.0)
    boot, t, loo, k, idsw = _expected_d10(*vals)
    assert boot > -1 and t > -1 and loo > -1 and idsw <= 0
    assert _pin(tmp_path, vals) == 0
    assert _last(capsys) == "pin_ok True"


def test_proxy_d10_pin_ok_false_if_idsw_positive_only(tmp_path, capsys):
    h12, h8, i12, i8 = _vals(n=20, dh=2.0)
    i12 = np.asarray(i8) + 0.5
    boot, t, loo, k, idsw = _expected_d10(h12, h8, i12, i8)
    assert boot > -1 and t > -1 and loo > -1 and idsw > 0
    _pin(tmp_path, (h12, h8, i12, i8))
    assert _last(capsys) == "pin_ok False"


def test_proxy_d10_pin_ok_false_if_t_bound_fails_only(tmp_path, capsys):
    vals = _d10_vals_from_d([1.7, -1.0, 3.6, 0.4, -0.8, 5.2, -0.7])
    boot, t, loo, k, idsw = _expected_d10(*vals)
    assert boot > -1 and t <= -1 and loo > -1 and idsw <= 0
    assert _pin(tmp_path, vals) == 0
    assert _last(capsys) == "pin_ok False"


def test_proxy_d10_pin_ok_false_if_loo_bound_fails_only(tmp_path, capsys):
    vals = _d10_vals_from_d([-1.6, 0.0, -0.4, 0.5, 0.1, 0.1])
    boot, t, loo, k, idsw = _expected_d10(*vals)
    assert boot > -1 and t > -1 and loo <= -1 and idsw <= 0
    assert _pin(tmp_path, vals) == 0
    assert _last(capsys) == "pin_ok False"


def test_proxy_d10_pin_ok_false_if_boot_bound_fails(tmp_path, capsys):
    vals = _d10_vals_from_d([-2.0, -1.5, -1.2, -3.0, -1.1])      # boot, t and loo all fail
    assert _expected_d10(*vals)[0] <= -1
    assert _pin(tmp_path, vals) == 0
    assert _last(capsys) == "pin_ok False"


@pytest.mark.parametrize("args,want", [((0.0, 0.0, 0.0, 0.0), True), ((-1.0, 0, 0, 0), False),
                                       ((0, -1.0, 0, 0), False), ((0, 0, -1.0, 0), False),
                                       ((0, 0, 0, 1e-9), False), ((-0.99, -0.99, -0.99, 0.0), True)])
def test_pin_ok_d10_each_condition(args, want):
    from sdb.gate_stats import pin_ok_d10
    assert pin_ok_d10(*args) is want    # boot, t, loo must be > -1 (strict), idsw <= 0


def test_proxy_d10_ignores_other_schedules_and_needs_same_sequences(tmp_path, capsys):
    vals = _vals()
    b1, a1 = _d10_files(tmp_path, vals, "x", extra=True)
    b2, a2 = _d10_files(tmp_path, vals, "y", extra=False)
    assert compute("proxy-d10", [b1, a1]) == compute("proxy-d10", [b2, a2])
    # different sequence sets -> exit 1, no pin_ok line
    r12, r8 = _d10_rows(*vals)
    r8 = [r for r in r8 if r["seq"] != "v_003"]
    assert main(["proxy-d10", str(write(tmp_path / "b.csv", r8)), str(write(tmp_path / "a.csv", r12))]) == 1
    assert "pin_ok" not in capsys.readouterr().out
    # missing phase
    r12, r8 = _d10_rows(*vals)
    r12 = [r for r in r12 if not (r["schedule"] == "stride12" and r["phase"] == 11 and r["seq"] == "v_002")]
    assert main(["proxy-d10", str(write(tmp_path / "b2.csv", r8)), str(write(tmp_path / "a2.csv", r12))]) == 1
    assert "pin_ok" not in capsys.readouterr().out


def test_g0018_equals_formula_seed_20261110(tmp_path):
    vals = _vals(n=45)
    lk, cand = _d10_files(tmp_path, vals)      # _d10_files returns (stride8 file, stride12 file)
    d = np.asarray(vals[0]) - np.asarray(vals[1])
    assert compute("G-0018", [cand, lk]) == [pytest.approx(_boot(d), abs=1e-9)]
    assert _boot(d) != _boot(d, seed=20261107)


def test_g0019_equals_formula(tmp_path):
    vals = _vals(n=45)
    lk, cand = _d10_files(tmp_path, vals)
    want = float(np.mean(np.asarray(vals[2]) - np.asarray(vals[3])))
    assert compute("G-0019", [cand, lk]) == [pytest.approx(want)]


@pytest.mark.parametrize("mode,bad", [("G-0018", BAD), ("G-0019", -BAD)])
def test_g0018_g0019_bad_when_phase_or_sequence_missing(tmp_path, mode, bad):
    vals = _vals(n=45)
    r12, r8 = _d10_rows(*vals)
    ok = compute(mode, [write(tmp_path / "a.csv", r12), write(tmp_path / "b.csv", r8)])
    assert ok != [bad]
    miss12 = [r for r in r12 if not (r["schedule"] == "stride12" and r["phase"] == 11 and r["seq"] == "v_003")]
    assert compute(mode, [write(tmp_path / "c.csv", miss12), write(tmp_path / "d.csv", r8)]) == [bad]
    miss8 = [r for r in r8 if not (r["schedule"] == "stride8" and r["phase"] == 7 and r["seq"] == "v_004")]
    assert compute(mode, [write(tmp_path / "e.csv", r12), write(tmp_path / "f.csv", miss8)]) == [bad]
    no_seq = [r for r in r8 if r["seq"] != "v_007"]
    assert compute(mode, [write(tmp_path / "g.csv", r12), write(tmp_path / "h.csv", no_seq)]) == [bad]
    r12s, r8s = _d10_rows(*_vals(n=44))
    assert compute(mode, [write(tmp_path / "i.csv", r12s), write(tmp_path / "j.csv", r8s)]) == [bad]
    assert compute(mode, [write(tmp_path / "k.csv", r12 + [r12[0]]), write(tmp_path / "l.csv", r8)]) == [bad]


def test_cli_g0018_g0019(tmp_path, capsys):
    vals = _vals(n=45)
    lk, cand = _d10_files(tmp_path, vals)
    assert main(["G-0018", str(cand), str(lk)]) == 0
    assert _last(capsys) == repr(compute("G-0018", [cand, lk])[0])
    assert main(["G-0019", str(cand), str(lk)]) == 0
    assert _last(capsys) == repr(compute("G-0019", [cand, lk])[0])
    for m in ("G-0018", "G-0019", "proxy-d10"):
        with pytest.raises(SystemExit):
            main([m, str(cand)])


# ---- D11: proxy-d11, G-0020, G-0021, G-0022 ----
def _d11_rows(h12, h8, i12, i8, m12, m8, seqs=None, extra=True):
    """Like _d10_rows with MOTA too; per-sequence phase means are the given values."""
    seqs = seqs or [f"v_{k:03d}" for k in range(len(h12))]
    r12, r8 = [], []
    for q, a, b, c, d, e, f in zip(seqs, h12, h8, i12, i8, m12, m8):
        def row(s, p, h, i, m):
            return dict(schedule=s, phase=p, seq=q, calls=1, frames=100, HOTA=h,
                        DetA=0, AssA=0, MOTA=m, IDF1=0, IDSW=i, config_sha256="")
        sg = lambda p: 1 if p % 2 else -1  # noqa: E731
        r12 += [row("stride12", p, a + sg(p), c + 2 * sg(p), e + 3 * sg(p)) for p in range(12)]
        r8 += [row("stride8", p, b + sg(p), d + 2 * sg(p), f + 3 * sg(p)) for p in range(8)]
        if extra:
            r12 += [row("stride8", p, 1.0, 999, -99.0) for p in range(8)] + [row("every", -1, 99.0, 999, 99.0)]
            r8 += [row("stride12", p, 1.0, 999, 99.0) for p in range(12)]
    return r12, r8


def _vals11(n=12, dh=0.5, di=-1.0, dm=2.0, seed=1):
    h12, h8, i12, i8 = _vals(n, dh, di, seed)
    rng = np.random.default_rng(seed + 100)
    m8 = rng.uniform(40, 80, n)
    m12 = m8 + dm + rng.normal(0, 0.5, n)
    return h12, h8, i12, i8, m12, m8


def _expected_d11(h12, h8, i12, i8, m12, m8):
    d = np.asarray(h12) - np.asarray(h8)
    n = len(d)
    b = lambda x: _boot(x, seed=20261113)  # noqa: E731
    boot = b(d)
    t = float(d.mean() - _st.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n))
    loos = [b(np.delete(d, k)) for k in range(n)]
    k = int(np.argmin(loos))
    idsw = float(np.mean(np.asarray(i12) - np.asarray(i8)))
    mota = float(np.mean(np.asarray(m12) - np.asarray(m8)))
    return boot, t, loos[k], k, idsw, mota


def _d11_files(tmp_path, vals, tag="", **kw):
    r12, r8 = _d11_rows(*vals, **kw)
    return write(tmp_path / f"base{tag}.csv", r8), write(tmp_path / f"att{tag}.csv", r12)


def _pin11(tmp_path, vals, capsys, tag=""):
    base, att = _d11_files(tmp_path, vals, tag)
    assert main(["proxy-d11", str(base), str(att)]) == 0
    return _last(capsys)


def test_proxy_d11_statistics_equal_formulas_and_cli(tmp_path, capsys):
    vals = _vals11()
    base, att = _d11_files(tmp_path, vals)
    boot, t, loo, k, idsw, mota = _expected_d11(*vals)
    assert boot != _expected_d10(*vals[:4])[0]                   # seed 20261113, not 20261110
    got = compute("proxy-d11", [base, att])
    assert got == [pytest.approx(boot, abs=1e-9), pytest.approx(t, abs=1e-9),
                   pytest.approx(loo, abs=1e-9), pytest.approx(idsw), pytest.approx(mota)]
    assert main(["proxy-d11", str(base), str(att)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 6
    assert lines[0] == f"proxy_d11_boot_lower {got[0]!r}"
    assert lines[1] == f"proxy_d11_t_lower {got[1]!r}"
    assert lines[2] == f"proxy_d11_loo_min_lower {got[2]!r} {sorted(f'v_{q:03d}' for q in range(12))[k]}"
    assert lines[3] == f"proxy_d11_idsw_diff {got[3]!r}"
    assert lines[4] == f"proxy_d11_mota_diff {got[4]!r}"
    assert lines[5] == f"pin_ok {boot > -1 and t > -1 and loo > -1 and idsw <= 0 and mota >= 1}"


@pytest.mark.parametrize("args,want", [((0.0, 0.0, 0.0, 0.0, 1.0), True), ((-1.0, 0, 0, 0, 1), False),
                                       ((0, -1.0, 0, 0, 1), False), ((0, 0, -1.0, 0, 1), False),
                                       ((0, 0, 0, 1e-9, 1), False), ((0, 0, 0, 0, 1 - 1e-9), False),
                                       ((-0.99, -0.99, -0.99, 0.0, 5.0), True)])
def test_pin_ok_d11_each_condition(args, want):
    from sdb.gate_stats import pin_ok_d11
    assert pin_ok_d11(*args) is want    # boot, t, loo > -1 (strict), idsw <= 0, mota >= 1


def test_proxy_d11_pin_ok_true_when_all_hold(tmp_path, capsys):
    vals = _vals11(n=20, dh=2.0, di=-3.0, dm=2.0)
    boot, t, loo, k, idsw, mota = _expected_d11(*vals)
    assert boot > -1 and t > -1 and loo > -1 and idsw <= 0 and mota >= 1
    assert _pin11(tmp_path, vals, capsys) == "pin_ok True"


def test_proxy_d11_pin_ok_false_if_mota_below_one_only(tmp_path, capsys):
    h12, h8, i12, i8, m12, m8 = _vals11(n=20, dh=2.0, di=-3.0)
    m12 = np.asarray(m8) + 0.9
    boot, t, loo, k, idsw, mota = _expected_d11(h12, h8, i12, i8, m12, m8)
    assert boot > -1 and t > -1 and loo > -1 and idsw <= 0 and mota < 1
    assert _pin11(tmp_path, (h12, h8, i12, i8, m12, m8), capsys) == "pin_ok False"
    m8 = np.round(m8)                                              # integers: means are exact
    m12 = m8 + 1.0                                                 # exactly +1 passes
    assert _pin11(tmp_path, (h12, h8, i12, i8, m12, m8), capsys, "x") == "pin_ok True"


def test_proxy_d11_pin_ok_false_if_idsw_positive_only(tmp_path, capsys):
    h12, h8, i12, i8, m12, m8 = _vals11(n=20, dh=2.0)
    i12 = np.asarray(i8) + 0.5
    boot, t, loo, k, idsw, mota = _expected_d11(h12, h8, i12, i8, m12, m8)
    assert boot > -1 and t > -1 and loo > -1 and idsw > 0 and mota >= 1
    assert _pin11(tmp_path, (h12, h8, i12, i8, m12, m8), capsys) == "pin_ok False"


def _d11_vals_from_d(d):
    h12, h8, i12, i8 = _d10_vals_from_d(d)
    return h12, h8, i12, i8, np.full(len(d), 52.0), np.full(len(d), 50.0)


def test_proxy_d11_pin_ok_false_if_t_bound_fails_only(tmp_path, capsys):
    for d in ([1.7, -1.0, 3.6, 0.4, -0.8, 5.2, -0.7], [1.7, -1.0, 3.6, 0.4, -0.8, 5.2, -0.6],
              [1.8, -1.1, 3.7, 0.4, -0.9, 5.3, -0.7]):
        vals = _d11_vals_from_d(d)
        boot, t, loo, k, idsw, mota = _expected_d11(*vals)
        if boot > -1 and t <= -1 and loo > -1:
            break
    else:
        pytest.fail("no t-only failure among the hand-built sets")
    assert idsw <= 0 and mota >= 1
    assert _pin11(tmp_path, vals, capsys) == "pin_ok False"


def test_proxy_d11_pin_ok_false_if_loo_bound_fails_only(tmp_path, capsys):
    for d in ([-1.6, 0.0, -0.4, 0.5, 0.1, 0.1], [-1.7, 0.0, -0.3, 0.5, 0.1, 0.2],
              [-1.8, 0.1, -0.3, 0.6, 0.2, 0.2]):
        vals = _d11_vals_from_d(d)
        boot, t, loo, k, idsw, mota = _expected_d11(*vals)
        if boot > -1 and t > -1 and loo <= -1:
            break
    else:
        pytest.fail("no loo-only failure among the hand-built sets")
    assert _pin11(tmp_path, vals, capsys) == "pin_ok False"


def test_proxy_d11_pin_ok_false_if_boot_bound_fails(tmp_path, capsys):
    vals = _d11_vals_from_d([-2.0, -1.5, -1.2, -3.0, -1.1])
    assert _expected_d11(*vals)[0] <= -1
    assert _pin11(tmp_path, vals, capsys) == "pin_ok False"


def test_proxy_d11_ignores_other_schedules_and_needs_same_sequences(tmp_path, capsys):
    vals = _vals11()
    b1, a1 = _d11_files(tmp_path, vals, "x", extra=True)
    b2, a2 = _d11_files(tmp_path, vals, "y", extra=False)
    assert compute("proxy-d11", [b1, a1]) == compute("proxy-d11", [b2, a2])
    r12, r8 = _d11_rows(*vals)
    r8 = [r for r in r8 if r["seq"] != "v_003"]
    assert main(["proxy-d11", str(write(tmp_path / "b.csv", r8)), str(write(tmp_path / "a.csv", r12))]) == 1
    assert "pin_ok" not in capsys.readouterr().out
    r12, r8 = _d11_rows(*vals)
    r12 = [r for r in r12 if not (r["schedule"] == "stride12" and r["phase"] == 11 and r["seq"] == "v_002")]
    assert main(["proxy-d11", str(write(tmp_path / "b2.csv", r8)), str(write(tmp_path / "a2.csv", r12))]) == 1
    assert "pin_ok" not in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["proxy-d11", str(b1)])


def test_g0020_g0021_g0022_equal_formulas(tmp_path):
    vals = _vals11(n=45)
    lk, cand = _d11_files(tmp_path, vals)
    h12, h8, i12, i8, m12, m8 = map(np.asarray, vals)
    assert compute("G-0020", [cand, lk]) == [pytest.approx(_boot(h12 - h8, seed=20261113), abs=1e-9)]
    assert _boot(h12 - h8, seed=20261113) != _boot(h12 - h8)
    assert compute("G-0021", [cand, lk]) == [pytest.approx(float(np.mean(i12 - i8)))]
    assert compute("G-0022", [cand, lk]) == [pytest.approx(float(np.mean(m12 - m8)))]


@pytest.mark.parametrize("mode,bad", [("G-0020", BAD), ("G-0021", -BAD), ("G-0022", BAD)])
def test_g0020_g0021_g0022_bad_when_phase_or_sequence_missing(tmp_path, mode, bad):
    assert bad in (-1e9, 1e9)
    vals = _vals11(n=45)
    r12, r8 = _d11_rows(*vals)
    ok = compute(mode, [write(tmp_path / "a.csv", r12), write(tmp_path / "b.csv", r8)])
    assert ok != [bad]
    miss12 = [r for r in r12 if not (r["schedule"] == "stride12" and r["phase"] == 11 and r["seq"] == "v_003")]
    assert compute(mode, [write(tmp_path / "c.csv", miss12), write(tmp_path / "d.csv", r8)]) == [bad]
    miss8 = [r for r in r8 if not (r["schedule"] == "stride8" and r["phase"] == 7 and r["seq"] == "v_004")]
    assert compute(mode, [write(tmp_path / "e.csv", r12), write(tmp_path / "f.csv", miss8)]) == [bad]
    no_seq = [r for r in r8 if r["seq"] != "v_007"]
    assert compute(mode, [write(tmp_path / "g.csv", r12), write(tmp_path / "h.csv", no_seq)]) == [bad]
    r12s, r8s = _d11_rows(*_vals11(n=44))
    assert compute(mode, [write(tmp_path / "i.csv", r12s), write(tmp_path / "j.csv", r8s)]) == [bad]
    assert compute(mode, [write(tmp_path / "k.csv", r12 + [r12[0]]), write(tmp_path / "l.csv", r8)]) == [bad]


def test_cli_g0020_g0021_g0022_print_value_last(tmp_path, capsys):
    vals = _vals11(n=45)
    lk, cand = _d11_files(tmp_path, vals)
    for m in ("G-0020", "G-0021", "G-0022"):
        assert main([m, str(cand), str(lk)]) == 0
        assert _last(capsys) == repr(compute(m, [cand, lk])[0])
        with pytest.raises(SystemExit):
            main([m, str(cand)])


# ---- D12: G-0023, G-0024, G-0025 ----
PAIRS12 = [("G-0023", "G-0020"), ("G-0024", "G-0021"), ("G-0025", "G-0022")]


@pytest.mark.parametrize("new,old", PAIRS12)
def test_g0023_g0025_equal_g0020_g0022(tmp_path, new, old):
    lk, cand = _d11_files(tmp_path, _vals11(n=45))
    assert compute(new, [cand, lk]) == compute(old, [cand, lk])
    assert main([new, str(cand), str(lk)]) == 0


@pytest.mark.parametrize("new,old", PAIRS12)
def test_g0023_g0025_bad_when_phase_or_sequence_missing(tmp_path, new, old):
    r12, r8 = _d11_rows(*_vals11(n=45))
    bad = compute(old, [write(tmp_path / "x.csv", [r for r in r12 if not (
        r["schedule"] == "stride12" and r["phase"] == 11 and r["seq"] == "v_003")]),
        write(tmp_path / "y.csv", r8)])
    assert bad[0] in (-1e9, 1e9)
    assert compute(new, [write(tmp_path / "a.csv", [r for r in r12 if not (
        r["schedule"] == "stride12" and r["phase"] == 11 and r["seq"] == "v_003")]),
        write(tmp_path / "b.csv", r8)]) == bad
    assert compute(new, [write(tmp_path / "c.csv", r12),
                         write(tmp_path / "d.csv", [r for r in r8 if r["seq"] != "v_007"])]) == bad


def test_cli_g0023_g0025_print_value_last(tmp_path, capsys):
    lk, cand = _d11_files(tmp_path, _vals11(n=45))
    for m in ("G-0023", "G-0024", "G-0025"):
        assert main([m, str(cand), str(lk)]) == 0
        assert _last(capsys) == repr(compute(m, [cand, lk])[0])
        with pytest.raises(SystemExit):
            main([m, str(cand)])


# ---- D13: G-0026, G-0027, G-0028 ----
PAIRS13 = [("G-0026", "G-0020"), ("G-0027", "G-0021"), ("G-0028", "G-0022")]


@pytest.mark.parametrize("new,old", PAIRS13)
def test_g0026_g0028_equal_g0020_g0022(tmp_path, new, old):
    lk, cand = _d11_files(tmp_path, _vals11(n=45))
    assert compute(new, [cand, lk]) == compute(old, [cand, lk])
    assert main([new, str(cand), str(lk)]) == 0


@pytest.mark.parametrize("new,old", PAIRS13)
def test_g0026_g0028_bad_when_phase_or_sequence_missing(tmp_path, new, old):
    r12, r8 = _d11_rows(*_vals11(n=45))
    miss = [r for r in r12 if not (r["schedule"] == "stride12" and r["phase"] == 11
                                   and r["seq"] == "v_003")]
    bad = compute(new, [write(tmp_path / "a.csv", miss), write(tmp_path / "b.csv", r8)])
    assert bad == [{"G-0026": -1e9, "G-0027": 1e9, "G-0028": -1e9}[new]]
    assert bad == compute(old, [write(tmp_path / "x.csv", miss), write(tmp_path / "y.csv", r8)])
    assert compute(new, [write(tmp_path / "c.csv", r12),
                         write(tmp_path / "d.csv", [r for r in r8 if r["seq"] != "v_007"])]) == bad


def test_cli_g0026_g0028_print_value_last(tmp_path, capsys):
    lk, cand = _d11_files(tmp_path, _vals11(n=45))
    for m in ("G-0026", "G-0027", "G-0028"):
        assert main([m, str(cand), str(lk)]) == 0
        assert _last(capsys) == repr(compute(m, [cand, lk])[0])
        with pytest.raises(SystemExit):
            main([m, str(cand)])


# ---- D14: G-0029, G-0030, G-0031 (stride12 vs stride12, seed 20261117) ----
def _rows12(vals, drop=None, extra8=None):
    """vals: {seq: {col: 12 values}}; stride12 rows (+ optional bogus stride8 rows)."""
    rows = []
    for q, cols in vals.items():
        for p in range(12):
            if drop == (q, p):
                continue
            rows.append(dict(schedule="stride12", phase=p, seq=q, calls=1, frames=100,
                             HOTA=cols["HOTA"][p], DetA=0, AssA=0, MOTA=cols["MOTA"][p], IDF1=0,
                             IDSW=cols["IDSW"][p], config_sha256=""))
        if extra8:
            for p in range(8):
                rows.append(dict(schedule="stride8", phase=p, seq=q, calls=1, frames=100,
                                 HOTA=extra8, DetA=0, AssA=0, MOTA=extra8, IDF1=0, IDSW=extra8,
                                 config_sha256=""))
    return rows


def _vals14(seed, n=45):
    rng = np.random.default_rng(seed)
    return {f"v_{i:03d}": {"HOTA": list(rng.normal(50, 5, 12)), "MOTA": list(rng.normal(60, 5, 12)),
                           "IDSW": list(rng.integers(0, 30, 12).astype(float))} for i in range(n)}


def _d14_files(tmp_path, n=45):
    a, b = _vals14(1, n), _vals14(2, n)
    return a, b, write(tmp_path / "cand.csv", _rows12(a)), write(tmp_path / "lk12.csv", _rows12(b))


def _direct14(a, b, col):
    seqs = sorted(a)
    return np.array([np.mean(a[q][col]) - np.mean(b[q][col]) for q in seqs])


def test_g0029_g0030_g0031_equal_direct_numpy(tmp_path):
    a, b, cand, lk = _d14_files(tmp_path)
    d = _direct14(a, b, "HOTA")
    idx = np.random.default_rng(20261117).integers(0, 45, size=(10000, 45))
    assert compute("G-0029", [cand, lk]) == [pytest.approx(float(np.percentile(d[idx].mean(axis=1), 2.5)), abs=1e-12)]
    idx13 = np.random.default_rng(20261113).integers(0, 45, size=(10000, 45))
    assert compute("G-0029", [cand, lk])[0] != float(np.percentile(d[idx13].mean(axis=1), 2.5))
    assert compute("G-0030", [cand, lk]) == [pytest.approx(float(np.mean(_direct14(a, b, "MOTA"))))]
    assert compute("G-0031", [cand, lk]) == [pytest.approx(float(np.mean(_direct14(a, b, "IDSW"))))]


def test_d14_ignores_stride8_rows_in_either_file(tmp_path):
    a, b, cand, lk = _d14_files(tmp_path)
    cand8 = write(tmp_path / "c8.csv", _rows12(a, extra8=-777.0))
    lk8 = write(tmp_path / "l8.csv", _rows12(b, extra8=999.0))
    for m in ("G-0029", "G-0030", "G-0031"):
        assert compute(m, [cand8, lk8]) == compute(m, [cand, lk])


@pytest.mark.parametrize("mode,bad", [("G-0029", -1e9), ("G-0030", -1e9), ("G-0031", 1e9)])
def test_d14_sentinels(tmp_path, mode, bad):
    a, b, cand, lk = _d14_files(tmp_path)
    assert compute(mode, [cand, lk]) != [bad]
    miss_c = write(tmp_path / "mc.csv", _rows12(a, drop=("v_003", 11)))
    miss_l = write(tmp_path / "ml.csv", _rows12(b, drop=("v_004", 11)))
    assert compute(mode, [miss_c, lk]) == [bad]
    assert compute(mode, [cand, miss_l]) == [bad]
    b44 = {q: v for q, v in b.items() if q != "v_007"}
    assert compute(mode, [cand, write(tmp_path / "l44.csv", _rows12(b44))]) == [bad]
    other = dict(b44); other["w_999"] = b["v_007"]          # 45 sequences, different set
    assert compute(mode, [cand, write(tmp_path / "lo.csv", _rows12(other))]) == [bad]
    a44 = {q: v for q, v in a.items() if q != "v_007"}
    assert compute(mode, [write(tmp_path / "c44.csv", _rows12(a44)), write(tmp_path / "l44b.csv", _rows12(b44))]) == [bad]


def test_cli_g0029_g0031_print_value_last(tmp_path, capsys):
    _, _, cand, lk = _d14_files(tmp_path)
    for m in ("G-0029", "G-0030", "G-0031"):
        assert main([m, str(cand), str(lk)]) == 0
        assert _last(capsys) == repr(compute(m, [cand, lk])[0])
        with pytest.raises(SystemExit):
            main([m, str(cand)])


# ---- D15: G-0032, G-0033, G-0034 (CAND BASE) and proxy-d15 BASE CAND, seed 20261124 ----
def test_g0032_g0033_g0034_equal_direct_numpy_with_seed_20261124(tmp_path):
    a, b, cand, base = _d14_files(tmp_path)
    d = _direct14(a, b, "HOTA")
    idx = np.random.default_rng(20261124).integers(0, 45, size=(10000, 45))
    want = float(np.percentile(d[idx].mean(axis=1), 2.5))
    assert compute("G-0032", [cand, base]) == [pytest.approx(want, abs=1e-12)]
    idx17 = np.random.default_rng(20261117).integers(0, 45, size=(10000, 45))
    assert compute("G-0032", [cand, base])[0] != float(np.percentile(d[idx17].mean(axis=1), 2.5))
    assert compute("G-0033", [cand, base]) == [pytest.approx(float(np.mean(_direct14(a, b, "MOTA"))))]
    assert compute("G-0034", [cand, base]) == [pytest.approx(float(np.mean(_direct14(a, b, "IDSW"))))]


def test_d15_ignores_stride8_rows_in_either_file(tmp_path):
    a, b, cand, base = _d14_files(tmp_path)
    cand8 = write(tmp_path / "c8.csv", _rows12(a, extra8=-777.0))
    base8 = write(tmp_path / "b8.csv", _rows12(b, extra8=999.0))
    for m in ("G-0032", "G-0033", "G-0034"):
        assert compute(m, [cand8, base8]) == compute(m, [cand, base])
    assert compute("proxy-d15", [base8, cand8]) == compute("proxy-d15", [base, cand])


@pytest.mark.parametrize("mode,bad", [("G-0032", -1e9), ("G-0033", -1e9), ("G-0034", 1e9)])
def test_d15_sentinels(tmp_path, mode, bad):
    a, b, cand, base = _d14_files(tmp_path)
    assert compute(mode, [cand, base]) != [bad]
    miss = write(tmp_path / "mc.csv", _rows12(a, drop=("v_003", 11)))
    assert compute(mode, [miss, base]) == [bad]
    assert compute(mode, [cand, write(tmp_path / "mb.csv", _rows12(b, drop=("v_004", 0)))]) == [bad]
    b44 = {q: v for q, v in b.items() if q != "v_007"}
    other = dict(b44); other["w_999"] = b["v_007"]          # 45 sequences, different set
    assert compute(mode, [cand, write(tmp_path / "bo.csv", _rows12(other))]) == [bad]
    assert compute(mode, [cand, write(tmp_path / "b44.csv", _rows12(b44))]) == [bad]


def _shifted(b, dh, dm, di):
    return {q: {"HOTA": [x + dh for x in v["HOTA"]], "MOTA": [x + dm for x in v["MOTA"]],
                "IDSW": [x + di for x in v["IDSW"]]} for q, v in b.items()}


def test_proxy_d15_values_are_the_gate_values_and_pin_ok(tmp_path, capsys):
    a, b, cand, base = _d14_files(tmp_path)
    got = compute("proxy-d15", [base, cand])                 # BASE first
    assert got[:3] == [compute(m, [cand, base])[0] for m in ("G-0032", "G-0033", "G-0034")]
    b = _vals14(2)
    base = write(tmp_path / "base.csv", _rows12(b))
    for (dh, dm, di), ok in (((1.0, 0.5, 0.0), True), ((1.0, 0.5, -2.0), True),
                             ((1.0, 0.5, 0.5), False), ((1.0, 0.0, 0.0), False),
                             ((-0.01, 0.5, 0.0), False)):
        c = write(tmp_path / "c.csv", _rows12(_shifted(b, dh, dm, di)))
        v = compute("proxy-d15", [base, c])
        assert v[3] is ok, (dh, dm, di, v)
        assert main(["proxy-d15", str(base), str(c)]) == 0
        lines = capsys.readouterr().out.strip().splitlines()
        assert [ln.split()[0] for ln in lines] == ["hota_ci_lower", "mota_mean", "idsw_mean", "pin_ok"]
        assert [float(ln.split()[1]) for ln in lines[:3]] == v[:3]
        assert lines[3] == f"pin_ok {ok}"


def test_proxy_d15_invalid_files_give_sentinels_and_pin_ok_false(tmp_path, capsys):
    a, b, cand, base = _d14_files(tmp_path)
    miss = write(tmp_path / "mc.csv", _rows12(a, drop=("v_003", 5)))
    other = {(q if q != "v_007" else "w_999"): v for q, v in b.items()}
    for bp, cp in ((base, miss), (write(tmp_path / "bo.csv", _rows12(other)), cand),
                   (tmp_path / "none.csv", cand)):
        assert compute("proxy-d15", [bp, cp]) == [-1e9, -1e9, 1e9, False]
        assert main(["proxy-d15", str(bp), str(cp)]) == 0
        assert capsys.readouterr().out.strip().splitlines() == [
            "hota_ci_lower -1000000000.0", "mota_mean -1000000000.0", "idsw_mean 1000000000.0",
            "pin_ok False"]


def test_cli_g0032_g0034_print_value_last(tmp_path, capsys):
    _, _, cand, base = _d14_files(tmp_path)
    for m in ("G-0032", "G-0033", "G-0034"):
        assert main([m, str(cand), str(base)]) == 0
        assert _last(capsys) == repr(compute(m, [cand, base])[0])
        with pytest.raises(SystemExit):
            main([m, str(cand)])
    with pytest.raises(SystemExit):
        main(["proxy-d15", str(base)])


# ---- D16: G-0035, G-0036, G-0037 (CAND BASE, 7 MOT17 train sequences, no resampling) and
# ---- proxy-d16 BASE CAND (45 SportsMOT train sequences, seed 20261125) ----
MOT17_SEQS = ["MOT17-02", "MOT17-04", "MOT17-05", "MOT17-09", "MOT17-10", "MOT17-11", "MOT17-13"]
D16_GATES = (("G-0035", "HOTA", -1e9), ("G-0036", "MOTA", -1e9), ("G-0037", "IDSW", 1e9))


def _vals16(seed, seqs=MOT17_SEQS):
    rng = np.random.default_rng(seed)
    return {q: {"HOTA": list(rng.normal(50, 5, 12)), "MOTA": list(rng.normal(60, 5, 12)),
                "IDSW": list(rng.integers(0, 30, 12).astype(float))} for q in reversed(seqs)}


def _d16_files(tmp_path):
    a, b = _vals16(11), _vals16(12)
    return a, b, write(tmp_path / "sot.csv", _rows12(a)), write(tmp_path / "d10.csv", _rows12(b))


def test_g0035_g0036_g0037_equal_direct_numpy_mean_no_resampling(tmp_path):
    a, b, cand, base = _d16_files(tmp_path)
    for mode, col, _ in D16_GATES:
        d = np.array([np.mean(a[q][col]) - np.mean(b[q][col]) for q in sorted(a)])
        assert len(d) == 7
        assert compute(mode, [cand, base]) == [pytest.approx(float(np.mean(d)), abs=1e-12)]
    # CAND first: swapping the files flips the sign
    assert compute("G-0035", [base, cand])[0] == pytest.approx(-compute("G-0035", [cand, base])[0])


def test_d16_gates_ignore_stride8_rows_in_either_file(tmp_path):
    a, b, cand, base = _d16_files(tmp_path)
    cand8 = write(tmp_path / "c8.csv", _rows12(a, extra8=-777.0))
    base8 = write(tmp_path / "b8.csv", _rows12(b, extra8=999.0))
    for mode, _, _ in D16_GATES:
        assert compute(mode, [cand8, base8]) == compute(mode, [cand, base])


@pytest.mark.parametrize("mode,col,bad", D16_GATES)
def test_d16_gate_sentinels(tmp_path, mode, col, bad):
    a, b, cand, base = _d16_files(tmp_path)
    assert compute(mode, [cand, base]) != [bad]
    assert compute(mode, [write(tmp_path / "mc.csv", _rows12(a, drop=("MOT17-05", 11))), base]) == [bad]
    assert compute(mode, [cand, write(tmp_path / "mb.csv", _rows12(b, drop=("MOT17-13", 0)))]) == [bad]
    x = _vals16(13, ["MOT17-08"])
    assert compute(mode, [write(tmp_path / "c8s.csv", _rows12({**a, **x})),
                          write(tmp_path / "b8s.csv", _rows12({**b, **x}))]) == [bad]   # eighth sequence
    other = {(q if q != "MOT17-11" else "MOT17-12"): v for q, v in a.items()}
    other_b = {(q if q != "MOT17-11" else "MOT17-12"): v for q, v in b.items()}
    assert compute(mode, [write(tmp_path / "co.csv", _rows12(other)),
                          write(tmp_path / "bo.csv", _rows12(other_b))]) == [bad]       # different set of 7
    assert compute(mode, [cand, write(tmp_path / "bo2.csv", _rows12(other_b))]) == [bad]
    six = {q: v for q, v in a.items() if q != "MOT17-02"}
    six_b = {q: v for q, v in b.items() if q != "MOT17-02"}
    assert compute(mode, [write(tmp_path / "c6.csv", _rows12(six)),
                          write(tmp_path / "b6.csv", _rows12(six_b))]) == [bad]
    assert compute(mode, [tmp_path / "none.csv", base]) == [bad]


def test_cli_g0035_g0037_print_value_last(tmp_path, capsys):
    _, _, cand, base = _d16_files(tmp_path)
    for mode, _, _ in D16_GATES:
        assert main([mode, str(cand), str(base)]) == 0
        assert _last(capsys) == repr(compute(mode, [cand, base])[0])
        with pytest.raises(SystemExit):
            main([mode, str(cand)])


def test_proxy_d16_equals_direct_numpy_with_seed_20261125(tmp_path, capsys):
    a, b, cand, base = _d14_files(tmp_path)
    d = _direct14(a, b, "HOTA")
    idx = np.random.default_rng(20261125).integers(0, 45, size=(10000, 45))
    want = float(np.percentile(d[idx].mean(axis=1), 2.5))
    got = compute("proxy-d16", [base, cand])                 # BASE first
    assert got[0] == pytest.approx(want, abs=1e-12)
    idx24 = np.random.default_rng(20261124).integers(0, 45, size=(10000, 45))
    assert got[0] != float(np.percentile(d[idx24].mean(axis=1), 2.5))
    assert got[1] == pytest.approx(float(np.mean(_direct14(a, b, "MOTA"))), abs=1e-12)
    assert got[2] == pytest.approx(float(np.mean(_direct14(a, b, "IDSW"))), abs=1e-12)
    assert got[3] is bool(got[0] > 0 and got[1] > 0 and got[2] <= 0)
    assert main(["proxy-d16", str(base), str(cand)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == [f"hota_ci_lower {got[0]!r}", f"mota_mean {got[1]!r}", f"idsw_mean {got[2]!r}",
                     f"pin_ok {got[3]}"]


def test_proxy_d16_ignores_stride8_rows(tmp_path):
    a, b, cand, base = _d14_files(tmp_path)
    cand8 = write(tmp_path / "c8.csv", _rows12(a, extra8=-777.0))
    base8 = write(tmp_path / "b8.csv", _rows12(b, extra8=999.0))
    assert compute("proxy-d16", [base8, cand8]) == compute("proxy-d16", [base, cand])


def test_proxy_d16_pin_ok(tmp_path):
    b = _vals14(2)
    base = write(tmp_path / "base.csv", _rows12(b))
    for (dh, dm, di), ok in (((1.0, 0.5, 0.0), True), ((1.0, 0.5, -2.0), True),
                             ((1.0, 0.5, 0.5), False), ((1.0, 0.0, 0.0), False),
                             ((-0.01, 0.5, 0.0), False)):
        v = compute("proxy-d16", [base, write(tmp_path / "c.csv", _rows12(_shifted(b, dh, dm, di)))])
        assert v[3] is ok, (dh, dm, di, v)


def test_proxy_d16_invalid_files_give_sentinels_and_pin_ok_false(tmp_path, capsys):
    a, b, cand, base = _d14_files(tmp_path)
    miss = write(tmp_path / "mc.csv", _rows12(a, drop=("v_003", 5)))
    other = {(q if q != "v_007" else "w_999"): v for q, v in b.items()}
    x = _vals14(5, 46)
    c46 = write(tmp_path / "c46.csv", _rows12({**a, "v_045": x["v_045"]}))
    b46 = write(tmp_path / "b46.csv", _rows12({**b, "v_045": x["v_045"]}))
    for bp, cp in ((base, miss), (write(tmp_path / "bo.csv", _rows12(other)), cand),
                   (b46, c46), (tmp_path / "none.csv", cand)):
        assert compute("proxy-d16", [bp, cp]) == [-1e9, -1e9, 1e9, False]
        assert main(["proxy-d16", str(bp), str(cp)]) == 0
        assert capsys.readouterr().out.strip().splitlines() == [
            "hota_ci_lower -1000000000.0", "mota_mean -1000000000.0", "idsw_mean 1000000000.0",
            "pin_ok False"]
    with pytest.raises(SystemExit):
        main(["proxy-d16", str(base)])


# ---- D17: G-0038, G-0039, G-0040 (CAND BASE, 7 MOT17 train sequences, no resampling; as D16) ----
D17_GATES = (("G-0038", "HOTA", -1e9), ("G-0039", "MOTA", -1e9), ("G-0040", "IDSW", 1e9))


def _d17_files(tmp_path):
    a, b = _vals16(21), _vals16(22)
    return a, b, write(tmp_path / "sotg.csv", _rows12(a)), write(tmp_path / "d10.csv", _rows12(b))


def test_g0038_g0039_g0040_equal_direct_numpy_mean_no_resampling(tmp_path):
    a, b, cand, base = _d17_files(tmp_path)
    for mode, col, _ in D17_GATES:
        d = np.array([np.mean(a[q][col]) - np.mean(b[q][col]) for q in sorted(a)])
        assert len(d) == 7
        assert compute(mode, [cand, base]) == [pytest.approx(float(np.mean(d)), abs=1e-12)]
    assert compute("G-0038", [base, cand])[0] == pytest.approx(-compute("G-0038", [cand, base])[0])


def test_d17_gates_equal_the_d16_gates_and_ignore_stride8_rows(tmp_path):
    a, b, cand, base = _d17_files(tmp_path)
    cand8 = write(tmp_path / "c8.csv", _rows12(a, extra8=-777.0))
    base8 = write(tmp_path / "b8.csv", _rows12(b, extra8=999.0))
    for (m17, _, _), (m16, _, _) in zip(D17_GATES, D16_GATES):
        assert compute(m17, [cand8, base8]) == compute(m17, [cand, base]) == compute(m16, [cand, base])


@pytest.mark.parametrize("mode,col,bad", D17_GATES)
def test_d17_gate_sentinels(tmp_path, mode, col, bad):
    a, b, cand, base = _d17_files(tmp_path)
    assert compute(mode, [cand, base]) != [bad]
    assert compute(mode, [write(tmp_path / "mc.csv", _rows12(a, drop=("MOT17-05", 11))), base]) == [bad]
    assert compute(mode, [cand, write(tmp_path / "mb.csv", _rows12(b, drop=("MOT17-13", 0)))]) == [bad]
    x = _vals16(13, ["MOT17-08"])
    assert compute(mode, [write(tmp_path / "c8s.csv", _rows12({**a, **x})),
                          write(tmp_path / "b8s.csv", _rows12({**b, **x}))]) == [bad]
    other = {(q if q != "MOT17-11" else "MOT17-12"): v for q, v in a.items()}
    other_b = {(q if q != "MOT17-11" else "MOT17-12"): v for q, v in b.items()}
    assert compute(mode, [write(tmp_path / "co.csv", _rows12(other)),
                          write(tmp_path / "bo.csv", _rows12(other_b))]) == [bad]
    six = {q: v for q, v in a.items() if q != "MOT17-02"}
    six_b = {q: v for q, v in b.items() if q != "MOT17-02"}
    assert compute(mode, [write(tmp_path / "c6.csv", _rows12(six)),
                          write(tmp_path / "b6.csv", _rows12(six_b))]) == [bad]
    assert compute(mode, [tmp_path / "none.csv", base]) == [bad]


def test_cli_g0038_g0040_print_value_last(tmp_path, capsys):
    _, _, cand, base = _d17_files(tmp_path)
    for mode, _, _ in D17_GATES:
        assert main([mode, str(cand), str(base)]) == 0
        assert _last(capsys) == repr(compute(mode, [cand, base])[0])
        with pytest.raises(SystemExit):
            main([mode, str(cand)])


# ---- D18: G-0041, G-0042, G-0044 (CAND stride12 vs BASE stride8, 7 MOT17 train sequences, no
# ---- resampling) and proxy-d18 BASE CAND (45 SportsMOT train sequences, seed 20261125) ----
import json as _json

from sdb.gate_stats import proxy_d18

D18_GATES = (("G-0041", "HOTA", -1e9), ("G-0042", "IDSW", 1e9))


def _rows_k(vals, schedule, k, calls=None, frames=100, drop=None):
    rows = []
    for q, cols in vals.items():
        for p in range(k):
            if drop == (q, p):
                continue
            rows.append(dict(schedule=schedule, phase=p, seq=q,
                             calls=(calls[q][p] if calls else 1), frames=frames,
                             HOTA=cols["HOTA"][p % 12], DetA=0, AssA=0, MOTA=cols["MOTA"][p % 12],
                             IDF1=0, IDSW=cols["IDSW"][p % 12], config_sha256=""))
    return rows


def _vals18(seed, seqs=MOT17_SEQS):
    return _vals16(seed, seqs)


def _timing(path, vals, lf, schedule="stride12", drop=None, extra=None):
    jobs = [dict(schedule=schedule, phase=p, seq=q, frames=100, light_frames=None if lf[q][p] is None else int(lf[q][p]))
            for q in vals for p in range(12) if drop != (q, p)]
    Path(str(path) + ".timing.json").write_text(_json.dumps({"tracker": "lights", "jobs": jobs + (extra or [])}))


def _d18_files(tmp_path, seqs=MOT17_SEQS):
    a, b = _vals18(31, seqs), _vals18(32, seqs)
    rng = np.random.default_rng(33)
    calls12 = {q: list(rng.integers(5, 60, 12)) for q in a}
    calls8 = {q: list(rng.integers(5, 90, 8)) for q in b}
    lf = {q: list(rng.integers(0, 40, 12)) for q in a}
    cand = write(tmp_path / "lights.csv", _rows_k(a, "stride12", 12, calls12))
    base = write(tmp_path / "lk8.csv", _rows_k(b, "stride8", 8, calls8))
    _timing(cand, a, lf)
    ms = {q: (float(rng.uniform(20, 60)), float(rng.uniform(2, 15))) for q in a}
    cm = tmp_path / "cache_ms.csv"
    cm.write_text("seq,expensive_ms,light_ms\n" + "".join(f"{q},{e!r},{l!r}\n" for q, (e, l) in ms.items()))
    return dict(a=a, b=b, calls12=calls12, calls8=calls8, lf=lf, ms=ms, cand=cand, base=base, cm=cm)


def _t18(f):
    d = []
    for q in sorted(f["a"]):
        e, l = f["ms"][q]
        c = np.mean([(f["calls12"][q][p] * e + f["lf"][q][p] * l) / 100 for p in range(12)])
        b = np.mean([(f["calls8"][q][p] * e) / 100 for p in range(8)])
        d.append(c - b)
    return np.array(d)


def test_g0041_g0042_equal_direct_numpy_mean_no_resampling(tmp_path):
    f = _d18_files(tmp_path)
    for mode, col, _ in D18_GATES:
        d = np.array([np.mean(f["a"][q][col]) - np.mean(f["b"][q][col][:8]) for q in sorted(f["a"])])
        assert len(d) == 7
        assert compute(mode, [f["cand"], f["base"]]) == [pytest.approx(float(np.mean(d)), abs=1e-12)]


def test_d18_hota_idsw_gates_ignore_other_schedules(tmp_path):
    f = _d18_files(tmp_path)
    ref = [compute(m, [f["cand"], f["base"]]) for m, _, _ in D18_GATES]
    cand = write(tmp_path / "c_x.csv", _rows_k(f["a"], "stride12", 12, f["calls12"])
                 + _rows_k(f["a"], "stride8", 8) + _rows_k(f["a"], "every", 1))
    base = write(tmp_path / "b_x.csv", _rows_k(f["b"], "stride8", 8, f["calls8"])
                 + _rows_k(f["b"], "stride12", 12, f["calls12"]))
    assert [compute(m, [cand, base]) for m, _, _ in D18_GATES] == ref


@pytest.mark.parametrize("mode,col,bad", D18_GATES)
def test_d18_gate_sentinels(tmp_path, mode, col, bad):
    f = _d18_files(tmp_path)
    assert compute(mode, [f["cand"], f["base"]]) != [bad]
    a, b = f["a"], f["b"]
    assert compute(mode, [write(tmp_path / "mc.csv", _rows_k(a, "stride12", 12, drop=("MOT17-05", 11))), f["base"]]) == [bad]
    assert compute(mode, [f["cand"], write(tmp_path / "mb.csv", _rows_k(b, "stride8", 8, drop=("MOT17-13", 7)))]) == [bad]
    # a stride12 file as BASE (12 phases where 8 are required) and vice versa
    assert compute(mode, [f["cand"], write(tmp_path / "b12.csv", _rows_k(b, "stride12", 12))]) == [bad]
    assert compute(mode, [write(tmp_path / "c8.csv", _rows_k(a, "stride8", 8)), f["base"]]) == [bad]
    x = _vals18(13, ["MOT17-08"])
    assert compute(mode, [write(tmp_path / "c8s.csv", _rows_k({**a, **x}, "stride12", 12)),
                          write(tmp_path / "b8s.csv", _rows_k({**b, **x}, "stride8", 8))]) == [bad]
    six = {q: v for q, v in a.items() if q != "MOT17-02"}
    six_b = {q: v for q, v in b.items() if q != "MOT17-02"}
    assert compute(mode, [write(tmp_path / "c6.csv", _rows_k(six, "stride12", 12)),
                          write(tmp_path / "b6.csv", _rows_k(six_b, "stride8", 8))]) == [bad]
    assert compute(mode, [tmp_path / "none.csv", f["base"]]) == [bad]


def test_g0044_equals_direct_numpy(tmp_path):
    f = _d18_files(tmp_path)
    d = _t18(f)
    assert len(d) == 7
    got = compute("G-0044", [f["cand"], f["base"]], cache_ms=f["cm"])
    assert got == [pytest.approx(float(np.mean(d)), abs=1e-9)]


def test_g0044_default_cache_ms_path_is_results_d18_mot17_cache_ms(tmp_path, monkeypatch):
    f = _d18_files(tmp_path)
    (tmp_path / "results").mkdir()
    (tmp_path / "results/d18_mot17_cache_ms.csv").write_text(f["cm"].read_text())
    monkeypatch.chdir(tmp_path)
    assert compute("G-0044", [f["cand"], f["base"]]) == compute("G-0044", [f["cand"], f["base"]], cache_ms=f["cm"])
    assert compute("G-0044", [f["cand"], f["base"]]) != [1e9]


def test_g0044_uses_light_frames_and_ignores_base_light_frames(tmp_path):
    f = _d18_files(tmp_path)
    base = compute("G-0044", [f["cand"], f["base"]], cache_ms=f["cm"])[0]
    lf2 = {q: [x + 10 for x in v] for q, v in f["lf"].items()}
    _timing(f["cand"], f["a"], lf2)
    more = compute("G-0044", [f["cand"], f["base"]], cache_ms=f["cm"])[0]
    assert more == pytest.approx(base + 10 * np.mean([f["ms"][q][1] for q in f["a"]]) / 100, abs=1e-9)
    # a timing file beside BASE is not read
    _timing(f["base"], f["a"], f["lf"])
    assert compute("G-0044", [f["cand"], f["base"]], cache_ms=f["cm"]) == [more]


def test_g0044_sentinels(tmp_path):
    f = _d18_files(tmp_path)
    ok = compute("G-0044", [f["cand"], f["base"]], cache_ms=f["cm"])
    assert ok != [1e9]
    args = lambda c=f["cand"], b=f["base"], cm=f["cm"]: compute("G-0044", [c, b], cache_ms=cm)
    a, b = f["a"], f["b"]
    assert args(c=write(tmp_path / "mc.csv", _rows_k(a, "stride12", 12, f["calls12"], drop=("MOT17-05", 11)))) == [1e9]
    assert args(b=write(tmp_path / "mb.csv", _rows_k(b, "stride8", 8, f["calls8"], drop=("MOT17-13", 7)))) == [1e9]
    # timing: missing job, missing light_frames, missing file
    _timing(f["cand"], a, f["lf"], drop=("MOT17-09", 4))
    assert args() == [1e9]
    jobs = _json.loads(Path(str(f["cand"]) + ".timing.json").read_text())
    jobs["jobs"].append(dict(schedule="stride12", phase=4, seq="MOT17-09", frames=100))   # no light_frames
    Path(str(f["cand"]) + ".timing.json").write_text(_json.dumps(jobs))
    assert args() == [1e9]
    _timing(f["cand"], a, f["lf"])
    assert args() == ok
    _timing(f["cand"], a, {q: [None] * 12 for q in a})
    assert args() == [1e9]
    _timing(f["cand"], a, f["lf"])
    Path(str(f["cand"]) + ".timing.json").unlink()
    assert args() == [1e9]
    _timing(f["cand"], a, f["lf"])
    # cache_ms missing a sequence, or the file missing
    lines = f["cm"].read_text().splitlines()
    cm = tmp_path / "cm_short.csv"
    cm.write_text("\n".join(l for l in lines if not l.startswith("MOT17-10")) + "\n")
    assert args(cm=cm) == [1e9]
    assert args(cm=tmp_path / "none.csv") == [1e9]
    assert args(c=tmp_path / "none.csv") == [1e9]


def test_cli_g0041_g0042_g0044_print_value_last(tmp_path, capsys, monkeypatch):
    f = _d18_files(tmp_path)
    (tmp_path / "results").mkdir()
    (tmp_path / "results/d18_mot17_cache_ms.csv").write_text(f["cm"].read_text())
    monkeypatch.chdir(tmp_path)
    for mode in ("G-0041", "G-0042", "G-0044"):
        assert main([mode, str(f["cand"]), str(f["base"])]) == 0
        assert _last(capsys) == repr(compute(mode, [f["cand"], f["base"]])[0])
        with pytest.raises(SystemExit):
            main([mode, str(f["cand"])])


def _dev_caches(tmp_path, seqs):
    rng = np.random.default_rng(41)
    ms = {}
    for q in seqs:
        v = []
        for d in ("dets", "dets_light"):
            (tmp_path / d).mkdir(exist_ok=True)
            arr = rng.uniform(5, 50, 30).astype(np.float32)
            arr[0] = 9999.0                                      # frame 1 (warm-up) is excluded
            np.savez(tmp_path / d / f"{q}.npz", ms_per_frame=arr)
            v.append(float(np.mean(arr[1:].astype(np.float64))))
        ms[q] = tuple(v)
    return ms


def _dev18(tmp_path, n=45, dh=1.0, di=-1.0, lf_val=3):
    seqs = [f"v_{i:03d}" for i in range(n)]
    a, b = _vals14(51, n), _vals14(52, n)
    a = {q: {"HOTA": [x + dh for x in v["HOTA"]], "MOTA": v["MOTA"],
             "IDSW": [x + di for x in v["IDSW"]]} for q, v in a.items()}
    rng = np.random.default_rng(53)
    calls12 = {q: list(rng.integers(5, 60, 12)) for q in a}
    calls8 = {q: list(rng.integers(5, 90, 8)) for q in b}
    lf = {q: [lf_val] * 12 for q in a}
    cand = write(tmp_path / "cand.csv", _rows_k(a, "stride12", 12, calls12))
    base = write(tmp_path / "base.csv", _rows_k(b, "stride8", 8, calls8) + _rows_k(b, "stride12", 12, calls12))
    _timing(cand, a, lf)
    ms = _dev_caches(tmp_path, seqs)
    return dict(a=a, b=b, calls12=calls12, calls8=calls8, lf=lf, ms=ms, cand=cand, base=base)


def test_proxy_d18_equals_direct_numpy(tmp_path, capsys):
    f = _dev18(tmp_path)
    dd, dl = tmp_path / "dets", tmp_path / "dets_light"
    got = proxy_d18(f["base"], f["cand"], dets_dir=dd, light_dir=dl)
    d = np.array([np.mean(f["a"][q]["HOTA"]) - np.mean(f["b"][q]["HOTA"][:8]) for q in sorted(f["a"])])
    idx = np.random.default_rng(20261125).integers(0, 45, size=(10000, 45))
    assert got[0] == pytest.approx(float(np.percentile(d[idx].mean(axis=1), 2.5)), abs=1e-12)
    di = np.array([np.mean(f["a"][q]["IDSW"]) - np.mean(f["b"][q]["IDSW"][:8]) for q in sorted(f["a"])])
    assert got[1] == pytest.approx(float(np.mean(di)), abs=1e-12)
    tc, tb = [], []
    for q in sorted(f["a"]):
        e, l = f["ms"][q]
        tc.append(np.mean([(f["calls12"][q][p] * e + 3 * l) / 100 for p in range(12)]))
        tb.append(np.mean([(f["calls8"][q][p] * e) / 100 for p in range(8)]))
    assert got[2] == pytest.approx(float(np.mean(tc)), abs=1e-9)
    assert got[3] == pytest.approx(float(np.mean(tb)), abs=1e-9)
    assert got[4] == pytest.approx(float(np.mean(np.array(tc) - np.array(tb))), abs=1e-9)
    assert got[5] is bool(got[0] > -1 and got[1] <= 0 and got[4] < 0)


def test_proxy_d18_cli_prints_six_lines_pin_ok_last(tmp_path, capsys, monkeypatch):
    f = _dev18(tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs/dets").mkdir(parents=True)
    (tmp_path / "runs/dets_light").mkdir(parents=True)
    (tmp_path / "runs/dets/sportsmot_train").symlink_to(tmp_path / "dets")
    (tmp_path / "runs/dets_light/sportsmot_train").symlink_to(tmp_path / "dets_light")
    got = compute("proxy-d18", [f["base"], f["cand"]])
    assert main(["proxy-d18", str(f["base"]), str(f["cand"])]) == 0
    assert capsys.readouterr().out.strip().splitlines() == [
        f"hota_ci_lower {got[0]!r}", f"idsw_mean {got[1]!r}", f"time_cand {got[2]!r}",
        f"time_base {got[3]!r}", f"time_diff {got[4]!r}", f"pin_ok {got[5]}"]
    with pytest.raises(SystemExit):
        main(["proxy-d18", str(f["base"])])


def test_proxy_d18_pin_ok_each_condition(tmp_path):
    dd, dl = tmp_path / "dets", tmp_path / "dets_light"
    # light cost zero, so time_diff < 0 depends on calls only: calls12 < calls8 * 8/12 needed; build directly
    seqs = [f"v_{i:03d}" for i in range(45)]
    ms = _dev_caches(tmp_path, seqs)
    b = _vals14(2)
    base = write(tmp_path / "base.csv", _rows_k(b, "stride8", 8, {q: [10] * 8 for q in b}))

    def pin(dh, di, calls, lf):
        a = {q: {"HOTA": [x + dh for x in v["HOTA"]], "MOTA": v["MOTA"], "IDSW": [x + di for x in v["IDSW"]]}
             for q, v in b.items()}
        cand = write(tmp_path / "c.csv", _rows_k(a, "stride12", 12, {q: [calls] * 12 for q in a}))
        _timing(cand, a, {q: [lf] * 12 for q in a})
        return proxy_d18(base, cand, dets_dir=dd, light_dir=dl)

    v = pin(0.0, 0.0, 5, 0)
    assert v[5] is True and v[4] < 0 and v[0] > -1 and v[1] <= 0
    assert pin(-3.0, 0.0, 5, 0)[5] is False                 # hota lower bound <= -1
    assert pin(0.0, 0.5, 5, 0)[5] is False                  # idsw positive
    assert pin(0.0, 0.0, 10, 0)[5] is False                 # time_diff == 0 when calls equal and no light
    assert pin(0.0, 0.0, 5, 10_000)[5] is False             # light cost pushes time_diff >= 0


def test_proxy_d18_invalid_inputs_give_sentinels(tmp_path):
    f = _dev18(tmp_path)
    dd, dl = tmp_path / "dets", tmp_path / "dets_light"
    want = [-1e9, 1e9, 1e9, 1e9, 1e9, False]
    miss = write(tmp_path / "m.csv", _rows_k(f["a"], "stride12", 12, f["calls12"], drop=("v_003", 5)))
    assert proxy_d18(f["base"], miss, dets_dir=dd, light_dir=dl) == want
    assert proxy_d18(f["base"], tmp_path / "none.csv", dets_dir=dd, light_dir=dl) == want
    # timing job missing or a cache file missing: HOTA/IDSW still valid, time sentinel, pin False
    _timing(f["cand"], f["a"], f["lf"], drop=("v_010", 0))
    v = proxy_d18(f["base"], f["cand"], dets_dir=dd, light_dir=dl)
    assert v[0] > -1e9 and v[4] == 1e9 and v[5] is False
    _timing(f["cand"], f["a"], f["lf"])
    (dd / "v_020.npz").unlink()
    v = proxy_d18(f["base"], f["cand"], dets_dir=dd, light_dir=dl)
    assert v[4] == 1e9 and v[5] is False


# ---- D19: G-0045, G-0046 (CAND stride12, 12 phases, vs BASE stride4, 4 phases; 25 sequences) ----

D19_GATES = (("G-0045", "HOTA", -1e9), ("G-0046", "IDSW", 1e9))
from sdb.gate_stats import D19_SEQS


def _vals19(seed, k, seqs=D19_SEQS):
    rng = np.random.default_rng(seed)
    return {q: {"HOTA": list(rng.normal(50, 5, k)), "IDSW": list(rng.integers(0, 30, k).astype(float))}
            for q in reversed(seqs)}


def _rows19(vals, schedule, k, drop=None):
    return [dict(schedule=schedule, phase=p, seq=q, calls=1, frames=100, HOTA=c["HOTA"][p], DetA=0,
                 AssA=0, MOTA=0, IDF1=0, IDSW=c["IDSW"][p], config_sha256="")
            for q, c in vals.items() for p in range(k) if drop != (q, p)]


def _d19_files(tmp_path):
    a, b = _vals19(41, 12), _vals19(42, 4)
    return a, b, write(tmp_path / "d10.csv", _rows19(a, "stride12", 12)), write(tmp_path / "lk4.csv", _rows19(b, "stride4", 4))


def test_g0045_equals_direct_numpy_bootstrap_with_seed(tmp_path):
    a, b, cand, base = _d19_files(tmp_path)
    d = np.array([np.mean(a[q]["HOTA"]) - np.mean(b[q]["HOTA"]) for q in sorted(a)])
    assert len(d) == 25
    rng = np.random.default_rng(20261125)
    means = np.array([d[rng.integers(0, 25, 25)].mean() for _ in range(10000)])
    assert compute("G-0045", [cand, base]) == [pytest.approx(float(np.percentile(means, 2.5)), abs=1e-9)]


def test_g0046_equals_direct_numpy_mean(tmp_path):
    a, b, cand, base = _d19_files(tmp_path)
    d = np.array([np.mean(a[q]["IDSW"]) - np.mean(b[q]["IDSW"]) for q in sorted(a)])
    assert compute("G-0046", [cand, base]) == [pytest.approx(float(np.mean(d)), abs=1e-12)]


def test_d19_gates_ignore_other_schedules(tmp_path):
    a, b, cand, base = _d19_files(tmp_path)
    ref = [compute(m, [cand, base]) for m, _, _ in D19_GATES]
    c2 = write(tmp_path / "c_x.csv", _rows19(a, "stride12", 12) + _rows19(a, "stride8", 8) + _rows19(a, "every", 1))
    b2 = write(tmp_path / "b_x.csv", _rows19(b, "stride4", 4) + _rows19(a, "stride12", 12))
    assert [compute(m, [c2, b2]) for m, _, _ in D19_GATES] == ref


@pytest.mark.parametrize("mode,col,bad", D19_GATES)
def test_d19_gate_sentinels(tmp_path, mode, col, bad):
    a, b, cand, base = _d19_files(tmp_path)
    assert compute(mode, [cand, base]) != [bad]
    assert compute(mode, [write(tmp_path / "mc.csv", _rows19(a, "stride12", 12, drop=(D19_SEQS[3], 11))), base]) == [bad]
    assert compute(mode, [cand, write(tmp_path / "mb.csv", _rows19(b, "stride4", 4, drop=(D19_SEQS[7], 3)))]) == [bad]
    # a stride12 file as BASE and a stride4 file as CAND (and vice versa)
    assert compute(mode, [cand, write(tmp_path / "b12.csv", _rows19(a, "stride12", 12))]) == [bad]
    assert compute(mode, [write(tmp_path / "c4.csv", _rows19(b, "stride4", 4)), base]) == [bad]
    assert compute(mode, [base, cand]) == [bad]
    for n in (24, 26):
        seqs = D19_SEQS[:n] if n == 24 else D19_SEQS + ["dancetrack0099"]
        ax, bx = _vals19(41, 12, seqs), _vals19(42, 4, seqs)
        assert compute(mode, [write(tmp_path / f"c{n}.csv", _rows19(ax, "stride12", 12)),
                              write(tmp_path / f"b{n}.csv", _rows19(bx, "stride4", 4))]) == [bad]
    b_other = _vals19(42, 4, D19_SEQS[:24] + ["dancetrack0099"])   # 25 but a different set
    assert compute(mode, [cand, write(tmp_path / "bo.csv", _rows19(b_other, "stride4", 4))]) == [bad]
    other = [f"dancetrack{i:04d}" for i in range(41, 66)]   # 25 names, equal in both files, not the val set
    assert compute(mode, [write(tmp_path / "co.csv", _rows19(_vals19(41, 12, other), "stride12", 12)),
                          write(tmp_path / "bq.csv", _rows19(_vals19(42, 4, other), "stride4", 4))]) == [bad]
    assert compute(mode, [tmp_path / "none.csv", base]) == [bad]


def test_d19_modes_cli_value_last_full_precision(tmp_path):
    a, b, cand, base = _d19_files(tmp_path)
    for mode, _, _ in D19_GATES:
        p = subprocess.run([sys.executable, "-m", "sdb.gate_stats", mode, str(cand), str(base)],
                           capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
        assert p.returncode == 0, p.stderr
        assert p.stdout.strip().splitlines()[-1] == repr(compute(mode, [cand, base])[0])
        bad = subprocess.run([sys.executable, "-m", "sdb.gate_stats", mode, str(cand)],
                             capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
        assert bad.returncode != 0


def test_d19_seqs_equals_val_directory_listing():
    import os
    d = Path(__file__).resolve().parents[1] / "data/dancetrack/val"
    if not d.is_dir():
        pytest.skip("data/dancetrack/val absent")
    assert D19_SEQS == sorted(os.listdir(d)) and len(D19_SEQS) == 25


# ---- D20: G-0047, G-0048 (CAND stride12, 12 phases, vs BASE stride8, 8 phases; 20 train2 sequences) ----

D20_GATES = (("G-0047", "HOTA", -1e9), ("G-0048", "IDSW", 1e9))
from sdb.gate_stats import D20_SEQS, SEED_D20


def _d20_files(tmp_path):
    a, b = _vals19(51, 12, D20_SEQS), _vals19(52, 8, D20_SEQS)
    return a, b, write(tmp_path / "d10.csv", _rows19(a, "stride12", 12)), write(tmp_path / "lk8.csv", _rows19(b, "stride8", 8))


def test_d20_seqs_literal():
    assert len(D20_SEQS) == 20 and D20_SEQS == sorted(D20_SEQS) and SEED_D20 == 20261202
    assert D20_SEQS[0] == "dancetrack0052" and D20_SEQS[-1] == "dancetrack0099"
    import os
    d = Path(__file__).resolve().parents[1] / "data/dancetrack/train2"
    if d.is_dir():
        assert D20_SEQS == sorted(x for x in os.listdir(d) if not x.startswith("."))


def test_g0047_equals_direct_numpy_bootstrap_with_seed(tmp_path):
    a, b, cand, base = _d20_files(tmp_path)
    d = np.array([np.mean(a[q]["HOTA"]) - np.mean(b[q]["HOTA"]) for q in sorted(a)])
    assert len(d) == 20
    idx = np.random.default_rng(20261202).integers(0, 20, size=(10000, 20))
    assert compute("G-0047", [cand, base]) == [pytest.approx(float(np.percentile(d[idx].mean(axis=1), 2.5)), abs=1e-9)]


def test_g0048_equals_direct_numpy_mean(tmp_path):
    a, b, cand, base = _d20_files(tmp_path)
    d = np.array([np.mean(a[q]["IDSW"]) - np.mean(b[q]["IDSW"]) for q in sorted(a)])
    assert compute("G-0048", [cand, base]) == [pytest.approx(float(np.mean(d)), abs=1e-12)]


def test_d20_gates_ignore_other_schedules(tmp_path):
    a, b, cand, base = _d20_files(tmp_path)
    ref = [compute(m, [cand, base]) for m, _, _ in D20_GATES]
    c2 = write(tmp_path / "c_x.csv", _rows19(a, "stride12", 12) + _rows19(a, "stride8", 8) + _rows19(a, "every", 1))
    b2 = write(tmp_path / "b_x.csv", _rows19(b, "stride8", 8) + _rows19(a, "stride12", 12))
    assert [compute(m, [c2, b2]) for m, _, _ in D20_GATES] == ref


@pytest.mark.parametrize("mode,col,bad", D20_GATES)
def test_d20_gate_sentinels(tmp_path, mode, col, bad):
    a, b, cand, base = _d20_files(tmp_path)
    assert compute(mode, [cand, base]) != [bad]
    assert compute(mode, [write(tmp_path / "mc.csv", _rows19(a, "stride12", 12, drop=(D20_SEQS[3], 11))), base]) == [bad]
    assert compute(mode, [cand, write(tmp_path / "mb.csv", _rows19(b, "stride8", 8, drop=(D20_SEQS[7], 7)))]) == [bad]
    assert compute(mode, [cand, write(tmp_path / "b12.csv", _rows19(a, "stride12", 12))]) == [bad]
    assert compute(mode, [write(tmp_path / "c8.csv", _rows19(b, "stride8", 8)), base]) == [bad]
    assert compute(mode, [base, cand]) == [bad]
    for n in (19, 21):
        seqs = D20_SEQS[:n] if n == 19 else D20_SEQS + ["dancetrack0100"]
        ax, bx = _vals19(51, 12, seqs), _vals19(52, 8, seqs)
        assert compute(mode, [write(tmp_path / f"c{n}.csv", _rows19(ax, "stride12", 12)),
                              write(tmp_path / f"b{n}.csv", _rows19(bx, "stride8", 8))]) == [bad]
    b_other = _vals19(52, 8, D20_SEQS[:19] + ["dancetrack0100"])
    assert compute(mode, [cand, write(tmp_path / "bo.csv", _rows19(b_other, "stride8", 8))]) == [bad]
    other = [f"dancetrack{i:04d}" for i in range(1, 21)]
    assert compute(mode, [write(tmp_path / "co.csv", _rows19(_vals19(51, 12, other), "stride12", 12)),
                          write(tmp_path / "bq.csv", _rows19(_vals19(52, 8, other), "stride8", 8))]) == [bad]
    assert compute(mode, [tmp_path / "none.csv", base]) == [bad]


def test_d20_modes_cli_value_last_full_precision(tmp_path):
    a, b, cand, base = _d20_files(tmp_path)
    for mode, _, _ in D20_GATES:
        p = subprocess.run([sys.executable, "-m", "sdb.gate_stats", mode, str(cand), str(base)],
                           capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
        assert p.returncode == 0, p.stderr
        assert p.stdout.strip().splitlines()[-1] == repr(compute(mode, [cand, base])[0])
        bad = subprocess.run([sys.executable, "-m", "sdb.gate_stats", mode, str(cand)],
                             capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
        assert bad.returncode != 0


# ---- D21: G-0049 (one CSV of sdb.e2e_time; per seq median of 3 repeats, d10_s12 - lk_s8; upper 97.5) ----

from sdb.gate_stats import D21_SEQS, SEED_D21

D21_FIELDS = ["seq", "arm", "repeat", "frames", "calls", "light_frames", "decode_ms", "det_ms",
              "track_ms", "e2e_ms_per_frame"]


def _d21_vals(seqs, seed=61):
    rng = np.random.default_rng(seed)
    return {q: {"d10_s12": list(rng.normal(20.0, 3.0, 3)), "lk_s8": list(rng.normal(19.0, 3.0, 3))}
            for q in seqs}


def _d21_rows(vals, extra=True, skip=None, add=None):
    rows = []
    for q, arms in vals.items():
        for r in (1, 2, 3):
            for arm in (("d10_s12", "lk_s8") if r % 2 else ("lk_s8", "d10_s12")):
                if skip == (q, arm, r):
                    continue
                rows.append(dict(seq=q, arm=arm, repeat=r, frames=100, calls=9, light_frames=91,
                                 decode_ms=1.0, det_ms=2.0, track_ms=3.0,
                                 e2e_ms_per_frame=repr(float(arms[arm][r - 1]))))
        if extra:
            for i, arm in enumerate(("lk_s4", "lk_s12", "lk_s1")):
                rows.append(dict(seq=q, arm=arm, repeat=1, frames=100, calls=1, light_frames=0,
                                 decode_ms=1.0, det_ms=2.0, track_ms=3.0, e2e_ms_per_frame=repr(7.0 + i)))
    if add is not None:
        rows.append(add)
    return rows


def _d21_write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=D21_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return path


def test_d21_constants_match_gate_text():
    import re
    import tomllib
    g = tomllib.loads((Path(__file__).resolve().parents[1] / "research/gates/G-0049.toml").read_text())
    names = re.findall(r"dancetrack\d{4}", g["metric"])
    assert D21_SEQS == sorted(set(names)) and len(D21_SEQS) == 20 and SEED_D21 == 20261203
    assert "default_rng(20261203)" in g["metric"] and "97.5" in g["metric"]


def test_g0049_equals_direct_numpy(tmp_path):
    v = _d21_vals(D21_SEQS)
    p = _d21_write(tmp_path / "d21.csv", _d21_rows(v))
    d = np.array([np.median(v[q]["d10_s12"]) - np.median(v[q]["lk_s8"]) for q in sorted(v)])
    idx = np.random.default_rng(20261203).integers(0, 20, size=(10000, 20))
    want = float(np.percentile(d[idx].mean(axis=1), 97.5))
    assert compute("G-0049", [p]) == [want]


def test_g0049_ignores_extra_arms(tmp_path):
    v = _d21_vals(D21_SEQS)
    ref = compute("G-0049", [_d21_write(tmp_path / "a.csv", _d21_rows(v))])
    assert compute("G-0049", [_d21_write(tmp_path / "b.csv", _d21_rows(v, extra=False))]) == ref
    odd = dict(seq="dancetrack0100", arm="lk_s4", repeat=1, frames=1, calls=1, light_frames=0,
               decode_ms=0.0, det_ms=0.0, track_ms=0.0, e2e_ms_per_frame="1e12")
    assert compute("G-0049", [_d21_write(tmp_path / "c.csv", _d21_rows(v, add=odd))]) == ref


def test_g0049_sentinels(tmp_path):
    v = _d21_vals(D21_SEQS)
    good = compute("G-0049", [_d21_write(tmp_path / "g.csv", _d21_rows(v))])
    assert good != [1e9]
    bad = lambda name, rows: compute("G-0049", [_d21_write(tmp_path / name, rows)])  # noqa: E731
    assert bad("s19.csv", _d21_rows(_d21_vals(D21_SEQS[:19]))) == [1e9]
    assert bad("s21.csv", _d21_rows(_d21_vals(D21_SEQS + ["dancetrack0100"]))) == [1e9]
    assert bad("other.csv", _d21_rows(_d21_vals(D21_SEQS[:19] + ["dancetrack0100"]))) == [1e9]
    for arm in ("d10_s12", "lk_s8"):   # 2 repeats of a gated arm
        assert bad(f"r2_{arm}.csv", _d21_rows(v, skip=(D21_SEQS[4], arm, 3))) == [1e9]
        four = dict(seq=D21_SEQS[4], arm=arm, repeat=4, frames=100, calls=9, light_frames=0,
                    decode_ms=1.0, det_ms=2.0, track_ms=3.0, e2e_ms_per_frame="20.0")
        assert bad(f"r4_{arm}.csv", _d21_rows(v, add=four)) == [1e9]
        dup = dict(four, repeat=1)   # 4 rows, repeat 1 twice
        assert bad(f"dup_{arm}.csv", _d21_rows(v, add=dup)) == [1e9]
        dup2 = dict(four, repeat=2)  # 3 rows but repeats 1, 2, 2
        assert bad(f"dup2_{arm}.csv", _d21_rows(v, skip=(D21_SEQS[4], arm, 3), add=dup2)) == [1e9]
    nan = dict(seq=D21_SEQS[0], arm="lk_s8", repeat=3, frames=100, calls=9, light_frames=0,
               decode_ms=1.0, det_ms=2.0, track_ms=3.0, e2e_ms_per_frame="nan")
    assert bad("nan.csv", _d21_rows(v, skip=(D21_SEQS[0], "lk_s8", 3), add=nan)) == [1e9]
    assert compute("G-0049", [tmp_path / "missing.csv"]) == [1e9]
    (tmp_path / "hdr.csv").write_text("seq,arm,repeat\n")
    assert compute("G-0049", [tmp_path / "hdr.csv"]) == [1e9]


def test_g0049_cli_value_last_full_precision(tmp_path):
    p = _d21_write(tmp_path / "d21.csv", _d21_rows(_d21_vals(D21_SEQS)))
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, "-m", "sdb.gate_stats", "G-0049", str(p)],
                       capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().splitlines()[-1] == repr(compute("G-0049", [p])[0])
    two = subprocess.run([sys.executable, "-m", "sdb.gate_stats", "G-0049", str(p), str(p)],
                         capture_output=True, text=True, cwd=root)
    assert two.returncode != 0


# ---- D23: pin-d23 (train1 threshold sweep), G-0050..G-0052 (train2, RT-DETR, pinned det_score) ----

import json as _json23  # noqa: E402

import sdb.gate_stats as _gs  # noqa: E402
from sdb.gate_stats import D23_SEQS, D23_THRESHOLDS, D23_TRAIN1_SEQS, SEED_D23  # noqa: E402

D23_GATES = (("G-0050", -1e9), ("G-0051", 1e9), ("G-0052", -1e9))
_T2_SHA = {q: f"{i + 1:064x}" for i, q in enumerate(D23_SEQS)}


def _manifest(tmp_path, sha=None, extra=(), drop=None, name="d23_train2_rtdetr.sha256"):
    sha = _T2_SHA if sha is None else sha
    lines = [f"{h}  runs/dets_rtdetr/train2/{q}.npz" for q, h in sha.items() if q != drop] + list(extra)
    p = tmp_path / name
    p.write_text("".join(x + "\n" for x in lines))
    return p


_CARRIER_BYTES = b'{"carrier": "d10 fixture"}\n'
_CARRIER_SHA = __import__("hashlib").sha256(_CARRIER_BYTES).hexdigest()
_LIGHT_SHA = {q: f"{i + 300:064x}" for i, q in enumerate(D23_SEQS)}


def _light_readme(path, sha=None, extra=(), drop=None):
    """A data_manifest/README.md stand-in: prose, other caches, and the 20 train2 light lines."""
    sha = _LIGHT_SHA if sha is None else sha
    lines = ["# data manifest", "", "```", f"{'a' * 64}  runs/dets_light/train1/dancetrack0001.npz",
             f"{'b' * 64}  runs/dets/train2/{D23_SEQS[0]}.npz"]
    lines += [f"{h}  runs/dets_light/train2/{q}.npz" for q, h in sha.items() if q != drop] + list(extra) + ["```"]
    Path(path).write_text("".join(x + "\n" for x in lines))
    return Path(path)


def _aux23(d):
    """The D10 carrier config and light README the CAND meta is checked against, in directory d."""
    c = Path(d) / "d10_attempt01.json"
    c.write_bytes(_CARRIER_BYTES)
    return c, _light_readme(Path(d) / "README.md")


def _meta(csv_path, det_score=0.5, dets=None, tracker="lk", drop_key=None, commit="c0ffee"):
    m = {"tracker": tracker, "det_score": det_score, "dets_sha256": dict(_T2_SHA if dets is None else dets),
         "argv": [], "config_sha256": None, "git_commit": commit}
    if tracker == "light":
        m["carrier_config_sha256"] = _CARRIER_SHA
        m["light_dets_sha256"] = dict(_LIGHT_SHA)
    if drop_key:
        del m[drop_key]
    Path(str(csv_path) + ".meta.json").write_text(_json23.dumps(m))
    return csv_path


def _d23_files(tmp_path, seqs=D23_SEQS, tag=""):
    """D10 file (stride12) and LK file (every, stride4/8/12/16), metas at 0.5 on the train2 manifest."""
    d10 = {q: c for q, c in _vals19(71, 12, seqs).items()}
    lk = {k: _vals19(72 + k, k, seqs) for k in (4, 8, 12, 16)}
    every = _vals19(90, 1, seqs)
    lk_rows = [dict(r, phase=-1) for r in _rows19(every, "every", 1)]
    for k in (4, 8, 12, 16):
        lk_rows += _rows19(lk[k], f"stride{k}", k)
    cand = _meta(write(tmp_path / f"d10{tag}.csv", _rows19(d10, "stride12", 12)), tracker="light")
    base = _meta(write(tmp_path / f"lk{tag}.csv", lk_rows))
    return d10, lk, cand, base


def _c23(mode, paths, man, t=0.5, carrier=None, light=None):
    c, r = _aux23(Path(man).parent)
    return compute(mode, paths, det_score=t, manifest=man, carrier=carrier or c, light_manifest=light or r)


def _direct23(d):
    n = len(d)
    idx = np.random.default_rng(20261208).integers(0, n, size=(10000, n))
    return float(np.percentile(d[idx].mean(axis=1), 2.5))


def test_d23_constants():
    assert SEED_D23 == 20261208 and D23_SEQS == D20_SEQS and len(D23_SEQS) == 20
    assert D23_THRESHOLDS == (0.3, 0.4, 0.5, 0.6, 0.7)
    assert len(D23_TRAIN1_SEQS) == 20 and D23_TRAIN1_SEQS == sorted(D23_TRAIN1_SEQS)
    assert not set(D23_TRAIN1_SEQS) & set(D23_SEQS)
    assert str(_gs.D23_MANIFEST).endswith("data_manifest/d23_train2_rtdetr.sha256")
    import os
    d = Path(__file__).resolve().parents[1] / "data/dancetrack/train1"
    if d.is_dir():
        assert D23_TRAIN1_SEQS == sorted(x for x in os.listdir(d) if not x.startswith("."))


def test_g0050_g0051_equal_direct_numpy(tmp_path):
    d10, lk, cand, base = _d23_files(tmp_path)
    man = _manifest(tmp_path)
    q = sorted(D23_SEQS)
    dh = np.array([np.mean(d10[s]["HOTA"]) - np.mean(lk[8][s]["HOTA"]) for s in q])
    di = np.array([np.mean(d10[s]["IDSW"]) - np.mean(lk[8][s]["IDSW"]) for s in q])
    assert _c23("G-0050", [cand, base], man) == [pytest.approx(_direct23(dh), abs=1e-9)]
    assert _c23("G-0051", [cand, base], man) == [pytest.approx(float(np.mean(di)), abs=1e-12)]


def test_g0052_equals_direct_numpy(tmp_path):
    d10, lk, cand, base = _d23_files(tmp_path)
    man = _manifest(tmp_path)
    d = np.array([np.mean(lk[8][s]["HOTA"]) - np.mean(lk[12][s]["HOTA"]) for s in sorted(D23_SEQS)])
    assert _c23("G-0052", [base], man) == [pytest.approx(_direct23(d), abs=1e-9)]


def test_d23_gates_det_score_other_than_pinned_value(tmp_path):
    d10, lk, cand, base = _d23_files(tmp_path)
    man = _manifest(tmp_path)
    good = {m: _c23(m, [cand, base] if m != "G-0052" else [base], man) for m, _ in D23_GATES}
    assert all(good[m] != [b] for m, b in D23_GATES)
    for m, b in D23_GATES:   # files made at 0.5, mode told 0.6 (or nothing)
        assert _c23(m, [cand, base] if m != "G-0052" else [base], man, t=0.6) == [b]
        assert _c23(m, [cand, base] if m != "G-0052" else [base], man, t=None) == [b]
    _meta(base, det_score=0.6)   # LK made at another threshold
    for m, b in D23_GATES:
        assert _c23(m, [cand, base] if m != "G-0052" else [base], man) == [b]
    _meta(base)
    _meta(cand, det_score=0.4, tracker="light")   # D10 made at another threshold
    for m, b in D23_GATES[:2]:
        assert _c23(m, [cand, base], man) == [b]
    assert _c23("G-0052", [base], man) == good["G-0052"]


def test_d23_gates_meta_missing_or_incomplete(tmp_path):
    d10, lk, cand, base = _d23_files(tmp_path)
    man = _manifest(tmp_path)
    for key in ("det_score", "dets_sha256", "tracker"):
        _meta(base, drop_key=key)
        for m, b in D23_GATES:
            assert _c23(m, [cand, base] if m != "G-0052" else [base], man) == [b], (key, m)
    Path(str(base) + ".meta.json").unlink()
    for m, b in D23_GATES:
        assert _c23(m, [cand, base] if m != "G-0052" else [base], man) == [b]
    _meta(base)
    Path(str(base) + ".meta.json").write_text("not json")
    for m, b in D23_GATES:
        assert _c23(m, [cand, base] if m != "G-0052" else [base], man) == [b]


def test_d23_gates_tracker_in_meta(tmp_path):
    d10, lk, cand, base = _d23_files(tmp_path)
    man = _manifest(tmp_path)
    _meta(cand, tracker="lk")   # the D10 arm must be the light carrier
    for m, b in D23_GATES[:2]:
        assert _c23(m, [cand, base], man) == [b]
    _meta(cand, tracker="light")
    _meta(base, tracker="light")   # the LK arm must be lk
    for m, b in D23_GATES:
        assert _c23(m, [cand, base] if m != "G-0052" else [base], man) == [b]


def test_d23_gates_dets_sha_must_equal_train2_manifest(tmp_path):
    d10, lk, cand, base = _d23_files(tmp_path)
    man = _manifest(tmp_path)
    train1 = {q: f"{i + 100:064x}" for i, q in enumerate(D23_TRAIN1_SEQS)}   # made on train1 caches
    one_off = dict(_T2_SHA, **{D23_SEQS[5]: "f" * 64})
    for dets in (train1, one_off, {}):
        _meta(base, dets=dets)
        for m, b in D23_GATES:
            assert _c23(m, [cand, base] if m != "G-0052" else [base], man) == [b]
        _meta(base)
        _meta(cand, dets=dets, tracker="light")
        for m, b in D23_GATES[:2]:
            assert _c23(m, [cand, base], man) == [b]
        _meta(cand, tracker="light")
    # the manifest itself: missing, 19 lines, an extra line, another directory, a duplicate
    bad_mans = [tmp_path / "absent.sha256",
                _manifest(tmp_path, drop=D23_SEQS[0], name="m19"),
                _manifest(tmp_path, extra=[f"{'e' * 64}  runs/dets_rtdetr/train2/dancetrack0100.npz"], name="m21"),
                _manifest(tmp_path, extra=["junk"], name="mjunk"),
                _manifest(tmp_path, extra=[f"{_T2_SHA[D23_SEQS[0]]}  runs/dets_rtdetr/train2/{D23_SEQS[0]}.npz"],
                          name="mdup")]
    other_dir = tmp_path / "mdir"
    other_dir.write_text("".join(f"{h}  runs/dets/train2/{q}.npz\n" for q, h in _T2_SHA.items()))
    bad_mans.append(other_dir)
    for bm in bad_mans:
        for m, b in D23_GATES:
            assert _c23(m, [cand, base] if m != "G-0052" else [base], bm) == [b], (bm.name, m)


def test_d23_gates_seq_set_and_phases(tmp_path):
    d10, lk, cand, base = _d23_files(tmp_path)
    man = _manifest(tmp_path)
    for n, seqs in (("19", D23_SEQS[:19]), ("other", [f"dancetrack{i:04d}" for i in range(1, 21)])):
        sha = {q: f"{i + 1:064x}" for i, q in enumerate(seqs)}
        m2 = _manifest(tmp_path, sha=sha, name=f"man{n}")
        _, _, c2, b2 = _d23_files(tmp_path, seqs, tag=n)
        _meta(c2, dets=sha, tracker="light")
        _meta(b2, dets=sha)
        for m, b in D23_GATES:
            assert _c23(m, [c2, b2] if m != "G-0052" else [b2], m2) == [b], (n, m)
    # a missing phase in the D10 stride12, the LK stride8 or the LK stride12 rows
    c_miss = _meta(write(tmp_path / "cm.csv", _rows19(d10, "stride12", 12, drop=(D23_SEQS[3], 11))), tracker="light")
    for m, b in D23_GATES[:2]:
        assert _c23(m, [c_miss, base], man) == [b]
    every = [dict(r, phase=-1) for r in _rows19(_vals19(90, 1, D23_SEQS), "every", 1)]
    for k_drop in (8, 12):
        rows = list(every)
        for k in (4, 8, 12, 16):
            rows += _rows19(lk[k], f"stride{k}", k, drop=(D23_SEQS[2], k - 1) if k == k_drop else None)
        bm = _meta(write(tmp_path / f"lk_m{k_drop}.csv", rows))
        assert _c23("G-0052", [bm], man) == [-1e9]
        if k_drop == 8:
            for m, b in D23_GATES[:2]:
                assert _c23(m, [cand, bm], man) == [b]
    # swapped order: the LK file as CAND
    for m, b in D23_GATES[:2]:
        assert _c23(m, [base, cand], man) == [b]
    assert _c23("G-0052", [cand], man) == [-1e9]


def _cand_meta(cand, **kw):
    """Rewrite the CAND meta (light carrier) with fields replaced (None drops the key)."""
    p = Path(str(cand) + ".meta.json")
    m = _json23.loads(p.read_text())
    for k, v in kw.items():
        if v is None:
            m.pop(k, None)
        else:
            m[k] = v
    p.write_text(_json23.dumps(m))


def test_d23_d10_meta_carrier_config_must_be_d10_attempt01(tmp_path):
    d10, lk, cand, base = _d23_files(tmp_path)
    man = _manifest(tmp_path)
    good = {m: _c23(m, [cand, base] if m != "G-0052" else [base], man) for m, _ in D23_GATES}
    assert all(good[m] != [b] for m, b in D23_GATES)
    for v in ("0" * 64, None):   # another carrier config, or none recorded
        _cand_meta(cand, carrier_config_sha256=v)
        for m, b in D23_GATES[:2]:
            assert _c23(m, [cand, base], man) == [b], (v, m)
        assert _c23("G-0052", [base], man) == good["G-0052"]
        _meta(cand, tracker="light")
    other = tmp_path / "other.json"   # the config file itself differs from what the meta records
    other.write_bytes(b'{"carrier": "other"}\n')
    for m, b in D23_GATES[:2]:
        assert _c23(m, [cand, base], man, carrier=other) == [b]
        assert _c23(m, [cand, base], man, carrier=tmp_path / "absent.json") == [b]
    assert str(_gs.D23_CARRIER).endswith("configs/d10_attempt01.json")


def test_d23_d10_meta_light_dets_must_equal_readme_train2_lines(tmp_path):
    d10, lk, cand, base = _d23_files(tmp_path)
    man = _manifest(tmp_path)
    for v in (dict(_LIGHT_SHA, **{D23_SEQS[7]: "f" * 64}), {q: _LIGHT_SHA[q] for q in D23_SEQS[:19]}, None):
        _cand_meta(cand, light_dets_sha256=v)
        for m, b in D23_GATES[:2]:
            assert _c23(m, [cand, base], man) == [b], (m, v and len(v))
        _meta(cand, tracker="light")
    bad = [_light_readme(tmp_path / "r19.md", drop=D23_SEQS[3]),
           _light_readme(tmp_path / "rdup.md",
                         extra=[f"{_LIGHT_SHA[D23_SEQS[0]]}  runs/dets_light/train2/{D23_SEQS[0]}.npz"]),
           _light_readme(tmp_path / "r21.md", extra=[f"{'e' * 64}  runs/dets_light/train2/dancetrack0100.npz"]),
           _light_readme(tmp_path / "roff.md", sha=dict(_LIGHT_SHA, **{D23_SEQS[9]: "d" * 64})),
           tmp_path / "absent.md"]
    for r in bad:
        for m, b in D23_GATES[:2]:
            assert _c23(m, [cand, base], man, light=r) == [b], (r.name, m)
    assert _c23("G-0050", [cand, base], man) != [-1e9]
    assert str(_gs.D23_LIGHT_MANIFEST).endswith("data_manifest/README.md")


def test_d23_d10_and_lk_metas_same_git_commit(tmp_path):
    d10, lk, cand, base = _d23_files(tmp_path)
    man = _manifest(tmp_path)
    good = _c23("G-0052", [base], man)
    for cand_c, base_c in (("c0ffee", "beef"), (None, "c0ffee"), ("c0ffee", None), (None, None), ("", "")):
        _cand_meta(cand, git_commit=cand_c)
        _meta(base, commit=base_c) if base_c is not None else _meta(base, drop_key="git_commit")
        for m, b in D23_GATES[:2]:
            assert _c23(m, [cand, base], man) == [b], (cand_c, base_c, m)
        _meta(cand, tracker="light")
        _meta(base)
    _meta(base, commit="beef")   # G-0052 reads only the LK file: its commit alone does not matter
    assert _c23("G-0052", [base], man) == good


def test_d23_real_light_readme_has_the_20_train2_lines():
    readme = Path(__file__).resolve().parents[1] / "data_manifest/README.md"
    if readme.is_file():
        got = _gs._d23_light_manifest(readme)
        assert got is not None and sorted(got) == D23_SEQS


def test_d23_gates_cli(tmp_path, monkeypatch, capsys):
    d10, lk, cand, base = _d23_files(tmp_path)
    monkeypatch.setattr(_gs, "D23_MANIFEST", _manifest(tmp_path))
    c, r = _aux23(tmp_path)
    monkeypatch.setattr(_gs, "D23_CARRIER", c)
    monkeypatch.setattr(_gs, "D23_LIGHT_MANIFEST", r)
    for m, _ in D23_GATES:
        args = [m, str(cand), str(base)] if m != "G-0052" else [m, str(base)]
        assert main(args + ["--det-score", "0.5"]) == 0
        out = capsys.readouterr().out.strip().splitlines()
        assert out[-1] == repr(_c23(m, [Path(a) for a in args[1:]], _gs.D23_MANIFEST)[0])
        with pytest.raises(SystemExit) as e:   # --det-score required
            main(args)
        assert e.value.code == 2
        wrong = [m, str(cand)] if m != "G-0052" else [m, str(base), str(base)]
        with pytest.raises(SystemExit) as e:   # wrong CSV count
            main(wrong + ["--det-score", "0.5"])
        assert e.value.code == 2
    with pytest.raises(SystemExit) as e:   # --det-score only for the D23 gate modes
        main(["G-0047", str(cand), str(base), "--det-score", "0.5"])
    assert e.value.code == 2


def test_d23_gates_cli_default_manifest_absent_gives_sentinel(tmp_path, monkeypatch, capsys):
    d10, lk, cand, base = _d23_files(tmp_path)
    monkeypatch.setattr(_gs, "D23_MANIFEST", tmp_path / "absent.sha256")
    assert main(["G-0051", str(cand), str(base), "--det-score", "0.5"]) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1] == repr(1e9)


# pin-d23: five CSVs (schedule every, 20 train1 sequences), positions 0.3 .. 0.7

_T1_SHA = {q: f"{i + 500:064x}" for i, q in enumerate(D23_TRAIN1_SEQS)}


def _every_rows(h, seqs=D23_TRAIN1_SEQS):
    return [dict(schedule="every", phase=-1, seq=q, calls=100, frames=100, HOTA=h[q], DetA=0, AssA=0,
                 MOTA=0, IDF1=0, IDSW=0, config_sha256="") for q in seqs]


def _sweep(tmp_path, means=(40.0, 41.0, 43.0, 42.0, 39.0), seed=5):
    rng = np.random.default_rng(seed)
    paths = []
    for t, mu in zip(D23_THRESHOLDS, means):
        noise = rng.normal(0, 1, 20)
        noise -= noise.mean()
        h = {q: float(mu + noise[i]) for i, q in enumerate(D23_TRAIN1_SEQS)}
        p = write(tmp_path / f"every_t{t}.csv", _every_rows(h))
        _meta(p, det_score=t, dets=_T1_SHA)
        paths.append(p)
    return paths


def _pin_cli(paths, capsys):
    try:
        rc = main(["pin-d23", *map(str, paths)])
    except SystemExit as e:
        rc = e.code
    c = capsys.readouterr()
    return rc, c.out.strip().splitlines(), c.err


def test_pin_d23_prints_means_and_pin(tmp_path, capsys):
    paths = _sweep(tmp_path)
    rc, out, _ = _pin_cli(paths, capsys)
    assert rc == 0 and len(out) == 6
    for line, t, p in zip(out, D23_THRESHOLDS, paths):
        with open(p, newline="") as fh:
            want = float(np.mean([float(r["HOTA"]) for r in sorted(csv.DictReader(fh), key=lambda r: r["seq"])]))
        assert line == f"det_score={t!r} mean_hota={want!r}"
    assert out[-1] == "pin=0.5"


def test_pin_d23_ties_go_to_lower_threshold_and_edges(tmp_path, capsys):
    h = {q: 40.0 + i * 0.25 for i, q in enumerate(D23_TRAIN1_SEQS)}
    for case, means in (("tie", (1.0, 2.0, 2.0, 2.0, 1.0)), ("low", (5.0, 4.0, 3.0, 2.0, 1.0)),
                        ("high", (1.0, 2.0, 3.0, 4.0, 5.0)), ("flat", (0.0,) * 5)):
        d = tmp_path / case
        d.mkdir()
        paths = []
        for t, mu in zip(D23_THRESHOLDS, means):
            p = write(d / f"t{t}.csv", _every_rows({q: v + mu for q, v in h.items()}))
            paths.append(_meta(p, det_score=t, dets=_T1_SHA))
        rc, out, _ = _pin_cli(paths, capsys)
        want = {"tie": "0.4", "low": "0.3", "high": "0.7", "flat": "0.3"}[case]
        assert rc == 0 and out[-1] == f"pin={want}", case


def test_pin_d23_rejects_bad_inputs(tmp_path, capsys):
    paths = _sweep(tmp_path)
    assert _pin_cli(paths, capsys)[0] == 0
    assert _pin_cli(paths[:4], capsys)[0] == 2
    assert _pin_cli(paths + [paths[0]], capsys)[0] == 2
    assert _pin_cli([paths[1], paths[0], *paths[2:]], capsys)[0] == 2   # meta det_score != position
    h = {q: 40.0 for q in D23_TRAIN1_SEQS}

    def variant(name, rows=None, **meta):
        p = write(tmp_path / f"{name}.csv", rows if rows is not None else _every_rows(h))
        _meta(p, **{"det_score": 0.5, "dets": _T1_SHA, **meta})
        return _pin_cli([*paths[:2], p, *paths[3:]], capsys)

    assert variant("ok")[0] == 0
    assert variant("t", det_score=0.6)[0] == 2
    assert variant("trk", tracker="light")[0] == 2
    assert variant("sha", dets=dict(_T1_SHA, **{D23_TRAIN1_SEQS[0]: "a" * 64}))[0] == 2   # other caches
    assert variant("s19", rows=_every_rows(h, D23_TRAIN1_SEQS[:19]),
                   dets={q: _T1_SHA[q] for q in D23_TRAIN1_SEQS[:19]})[0] == 2
    assert variant("train2", rows=_every_rows({q: 40.0 for q in D23_SEQS}, D23_SEQS), dets=_T2_SHA)[0] == 2
    assert variant("dup", rows=_every_rows(h) + _every_rows(h)[:1])[0] == 2
    other = _every_rows(h) + [dict(_every_rows(h)[0], schedule="stride8", phase=0)]
    assert variant("sched", rows=other)[0] == 2
    nan = _every_rows(dict(h, **{D23_TRAIN1_SEQS[3]: float("nan")}))
    assert variant("nan", rows=nan)[0] == 2
    p = write(tmp_path / "nometa.csv", _every_rows(h))
    assert _pin_cli([*paths[:2], p, *paths[3:]], capsys)[0] == 2
    assert _pin_cli([*paths[:2], tmp_path / "absent.csv", *paths[3:]], capsys)[0] == 2
    with pytest.raises(SystemExit) as e:
        main(["pin-d23", *map(str, paths), "--det-score", "0.5"])
    assert e.value.code == 2


# ---- D25: pin-d25 (dev light-threshold sweep), G-0056..G-0058 (40 PersonPath22 gate videos) ----

import hashlib as _hl25  # noqa: E402

_UIDS25 = [f"uid_vid_{n:05d}" for n in range(300, 380, 2)]   # 40 stand-in gate uids
_DEV25 = [f"uid_vid_{n:05d}" for n in range(500, 518)]   # 18 stand-in dev uids (a smaller dev set)
_GATE25 = (("G-0056", -1e9), ("G-0057", -1e9), ("G-0058", -1e9))


def _h25(tag, q):
    return _hl25.sha256(f"{tag}:{q}".encode()).hexdigest()


class Fx25:
    """Every input of one D25 gate (or pin) evaluation in a temp dir: videos list, GT manifest, cache
    manifests, the five threshold configs, and CSVs with run_schedules / rescore metas."""

    def __init__(self, d: Path, seqs=None, dev=False, csv_seqs=None):
        self.d, self.dev = d, dev
        d.mkdir(parents=True, exist_ok=True)
        self.seqs = list(seqs if seqs is not None else (_DEV25 if dev else _UIDS25))
        data = "personpath22_d25dev" if dev else "personpath22_d25"
        tree = "pp22_d25dev" if dev else "pp22_d25"
        self.data, self.tree = data, tree
        self.videos = d / "videos.txt"
        self.videos.write_text("".join(q + "\n" for q in reversed(self.seqs)))   # sample order, not name order
        self.kf = {q: _h25("kf", q) for q in self.seqs}
        self.kfv = {q: _h25("kfv", q) for q in self.seqs}
        self.kfsha = _h25("keyframes", data)
        self.write_gt()
        self.rt = {q: _h25("rt", q) for q in self.seqs}
        self.light = {q: _h25("light", q) for q in self.seqs}
        self.man = d / "rtdetr.sha256"
        self.man.write_text("".join(f"{self.rt[q]}  runs/dets_rtdetr/{tree}/{q}.npz\n" for q in sorted(self.seqs)))
        self.lman = d / "light.sha256"
        self.lman.write_text("".join(f"{self.light[q]}  runs/dets_light/{tree}/{q}.npz\n"
                                     for q in sorted(self.seqs)))
        self.configs = {}
        for t in (0.3, 0.4, 0.5, 0.6, 0.7):
            p = d / f"cfg{t}.json"
            p.write_text(f'{{"carrier": "light", "light_score": {t}}}\n')
            self.configs[t] = p
        cs = self.seqs if csv_seqs is None else csv_seqs
        self.vals = {t: _vals19(1000 + int(t * 10), 12, cs) for t in (0.3, 0.4, 0.5, 0.6, 0.7)}
        self.lk = {k: _vals19(2000 + k, k, cs) for k in (8, 12)}

    def write_gt(self, lines=None):
        dd = self.data
        if lines is None:
            lines = ([f"{_h25('full', q)}  data/{dd}/{q}/gt/gt.txt" for q in sorted(self.seqs)]
                     + [f"{self.kfsha}  data/{dd}/keyframes.json"]
                     + [f"{self.kf[q]}  data/{dd}_kf/{q}/gt/gt.txt" for q in sorted(self.seqs)]
                     + [f"{self.kfv[q]}  data/{dd}_kfv/{q}/gt/gt.txt" for q in sorted(self.seqs)]
                     + [f"{_h25('dropped', dd)}  data/{dd}_kfv/dropped.json"])
        self.gt = self.d / "gt.sha256"
        self.gt.write_text("".join(x + "\n" for x in lines))
        return lines

    def meta(self, path, trk, t=None, visible=False, **over):
        m = {"tracker": trk, "det_score": 0.6, "dets_sha256": dict(self.rt), "argv": [], "config_sha256": None,
             "git_commit": "c0ffee", "eval_frames_sha256": self.kfsha,
             "eval_gt_sha256": dict(self.kfv if visible else self.kf)}
        if trk == "light":
            m["carrier_config_sha256"] = _hl25.sha256(self.configs[t].read_bytes()).hexdigest()
            m["light_dets_sha256"] = dict(self.light)
        if visible:
            m["rescored_from"] = "9" * 64
        for k, v in over.items():
            if v is _DROP25:
                m.pop(k, None)
            else:
                m[k] = v
        Path(str(path) + ".meta.json").write_text(_json23.dumps(m))
        return path

    def d10(self, t, visible=False, name=None, **over):
        p = write(self.d / (name or f"d10_t{t}{'_vis' if visible else ''}.csv"), _rows19(self.vals[t], "stride12", 12))
        return self.meta(p, "light", t, visible, **over)

    def lkfile(self, visible=False, name=None, **over):
        rows = _rows19(self.lk[8], "stride8", 8) + _rows19(self.lk[12], "stride12", 12)
        p = write(self.d / (name or f"lk{'_vis' if visible else ''}.csv"), rows)
        return self.meta(p, "lk", None, visible, **over)

    def run(self, mode, paths, t=0.3, det=0.6):
        return compute(mode, paths, det_score=det, light_score=t, videos=self.videos, gt_manifest=self.gt,
                       manifest=self.man, light_manifest=self.lman, configs=self.configs)

    def gate_paths(self, mode, t=0.3):
        if mode == "G-0056":
            return [self.d10(t), self.lkfile()]
        if mode == "G-0057":
            return [self.d10(t, visible=True), self.lkfile(visible=True)]
        return [self.d10(t), self.d10(0.5)]


_DROP25 = object()


def _direct25(d):
    idx = np.random.default_rng(20261210).integers(0, 40, (10000, 40))
    return float(np.percentile(d[idx].mean(axis=1), 2.5))


def test_d25_constants():
    import sdb.gate_stats as gs
    root = Path(gs.__file__).resolve().parents[1]
    assert gs.SEED_D25 == 20261210 and gs.D25_GATES == {"G-0056": BAD, "G-0057": BAD, "G-0058": BAD}
    assert gs.D25_THRESHOLDS == (0.3, 0.4, 0.5, 0.6, 0.7) and gs.D25_DET_SCORE == 0.6
    assert gs.D25_CONFIGS == {0.3: root / "configs/d25_light03.json", 0.4: root / "configs/d25_light04.json",
                              0.5: root / "configs/d10_attempt01.json", 0.6: root / "configs/d25_light06.json",
                              0.7: root / "configs/d25_light07.json"}
    assert gs.D25_GATE_VIDEOS == root / "data_manifest/d25_pp22_gate_videos.txt"
    assert gs.D25_GATE_GT == root / "data_manifest/d25_pp22_gate_gt.sha256"
    assert gs.D25_MANIFEST == root / "data_manifest/d25_pp22_gate_rtdetr.sha256"
    assert gs.D25_LIGHT_MANIFEST == root / "data_manifest/d25_pp22_gate_light.sha256"
    assert gs.D25_DEV_VIDEOS == root / "data_manifest/d25_pp22_dev_videos.txt"
    assert gs.D25_DEV_GT == root / "data_manifest/d25_pp22_dev_gt.sha256"
    assert gs.D25_DEV_MANIFEST == root / "data_manifest/d25_pp22_dev_rtdetr.sha256"
    assert gs.D25_DEV_LIGHT_MANIFEST == root / "data_manifest/d25_pp22_dev_light.sha256"
    assert gs.SEED_D24 == 20261209 and gs.D24_GATES == {"G-0053": BAD, "G-0054": gs.BAD_HI, "G-0055": BAD}


def test_d25_configs_differ_from_d10_only_in_light_score():
    import json
    root = Path(__file__).resolve().parents[1]
    base_txt = (root / "configs/d10_attempt01.json").read_text()
    base = json.loads(base_txt)
    assert base["light_score"] == 0.5 and '"light_score": 0.5,' in base_txt
    for tag, t in (("03", 0.3), ("04", 0.4), ("06", 0.6), ("07", 0.7)):
        txt = (root / f"configs/d25_light{tag}.json").read_text()
        assert json.loads(txt) == dict(base, light_score=t)
        assert txt == base_txt.replace('"light_score": 0.5,', f'"light_score": {t},')


def test_d25_values_equal_direct_bootstrap(tmp_path):
    f = Fx25(tmp_path)
    q = sorted(_UIDS25)
    for t in (0.3, 0.4, 0.6, 0.7):
        d56 = np.array([np.mean(f.vals[t][s]["HOTA"]) - np.mean(f.lk[8][s]["HOTA"]) for s in q])
        d58 = np.array([np.mean(f.vals[t][s]["HOTA"]) - np.mean(f.vals[0.5][s]["HOTA"]) for s in q])
        assert f.run("G-0056", f.gate_paths("G-0056", t), t) == [pytest.approx(_direct25(d56), abs=1e-9)]
        assert f.run("G-0057", f.gate_paths("G-0057", t), t) == [pytest.approx(_direct25(d56), abs=1e-9)]
        assert f.run("G-0058", f.gate_paths("G-0058", t), t) == [pytest.approx(_direct25(d58), abs=1e-9)]
    d = np.array([np.mean(f.vals[0.5][s]["HOTA"]) - np.mean(f.lk[8][s]["HOTA"]) for s in q])
    assert f.run("G-0056", f.gate_paths("G-0056", 0.5), 0.5) == [pytest.approx(_direct25(d), abs=1e-9)]
    assert _direct25(d) != pytest.approx(  # the seed matters
        float(np.percentile(d[np.random.default_rng(20261209).integers(0, 40, (10000, 40))].mean(1), 2.5)))


def test_d25_wrong_gt_tree_is_sentinel(tmp_path):
    """Review Focus: an amodal CSV given to G-0057, a visible one to G-0056 / G-0058."""
    f = Fx25(tmp_path)
    amodal, visible = f.gate_paths("G-0056"), f.gate_paths("G-0057")
    assert f.run("G-0056", amodal) != [BAD] and f.run("G-0057", visible) != [BAD]
    assert f.run("G-0057", amodal) == [BAD]
    assert f.run("G-0056", visible) == [BAD]
    assert f.run("G-0057", [visible[0], amodal[1]]) == [BAD]
    assert f.run("G-0057", [amodal[0], visible[1]]) == [BAD]
    assert f.run("G-0058", [f.d10(0.3, visible=True), f.d10(0.5)]) == [BAD]
    assert f.run("G-0058", [f.d10(0.3), f.d10(0.5, visible=True)]) == [BAD]
    for over in (dict(eval_gt_sha256=_DROP25), dict(eval_gt_sha256=None),
                 dict(eval_gt_sha256=dict(f.kf, **{_UIDS25[4]: "0" * 64}))):
        assert f.run("G-0056", [f.d10(0.3, name="x.csv", **over), f.lkfile()]) == [BAD], over
        assert f.run("G-0056", [f.d10(0.3), f.lkfile(name="y.csv", **over)]) == [BAD], over


def test_d25_wrong_carrier_config_is_sentinel(tmp_path):
    """Review Focus: a D10 CSV with the wrong carrier config (another threshold, or REF not at 0.5)."""
    f = Fx25(tmp_path)
    for mode, _ in _GATE25:
        assert f.run(mode, f.gate_paths(mode, 0.6), 0.6) != [BAD]
    d10_04 = f.d10(0.4)   # the D10 file was made at 0.4, the gate names 0.6
    assert f.run("G-0056", [d10_04, f.lkfile()], 0.6) == [BAD]
    assert f.run("G-0058", [d10_04, f.d10(0.5)], 0.6) == [BAD]
    vis04 = f.d10(0.4, visible=True)
    assert f.run("G-0057", [vis04, f.lkfile(visible=True)], 0.6) == [BAD]
    assert f.run("G-0058", [f.d10(0.6), f.d10(0.7, name="ref07.csv")], 0.6) == [BAD]   # REF not at 0.5
    assert f.run("G-0058", [f.d10(0.5, name="c05.csv"), f.d10(0.6, name="r06.csv")], 0.6) == [BAD]   # swapped
    assert f.run("G-0056", [f.d10(0.6, name="nocfg.csv", carrier_config_sha256=_DROP25), f.lkfile()], 0.6) == [BAD]
    cfg = dict(f.configs)
    f.configs[0.6] = tmp_path / "absent.json"   # the named config file is missing
    assert f.run("G-0056", [f.d10(0.4), f.lkfile()], 0.6) == [BAD]
    f.configs = cfg
    f.configs[0.6].write_text('{"carrier": "light", "light_score": 0.6, "edited": 1}\n')   # edited after the run
    assert f.run("G-0056", [Path(tmp_path / "d10_t0.6.csv"), f.lkfile()], 0.6) == [BAD]


@pytest.mark.parametrize("mode,bad", _GATE25)
def test_d25_scores_and_arguments(tmp_path, mode, bad):
    f = Fx25(tmp_path)
    p = f.gate_paths(mode, 0.3)
    assert f.run(mode, p, 0.3) != [bad]
    for t in (None, 0.35, 0.8, True):
        assert f.run(mode, p, t) == [bad], t
    for det in (None, 0.5, 0.6000001):
        assert f.run(mode, p, 0.3, det=det) == [bad], det
    assert f.run(mode, p[:1], 0.3) == [bad] and f.run(mode, p + p[:1], 0.3) == [bad]
    assert f.run(mode, p[::-1], 0.3) == [bad]   # swapped arms
    if mode == "G-0058":   # withdrawn when the pin is 0.5: CAND = REF config
        assert f.run(mode, [f.d10(0.5), f.d10(0.5, name="r.csv")], 0.5) == [bad]


@pytest.mark.parametrize("mode,bad", _GATE25)
def test_d25_meta_checks(tmp_path, mode, bad):
    f = Fx25(tmp_path)
    vis = mode == "G-0057"
    p = f.gate_paths(mode, 0.3)
    assert f.run(mode, p) != [bad]
    over_cases = [dict(det_score=0.5), dict(det_score=True), dict(dets_sha256=_DROP25),
                  dict(dets_sha256=dict(f.rt, **{_UIDS25[1]: "0" * 64})), dict(eval_frames_sha256="0" * 64),
                  dict(eval_frames_sha256=_DROP25), dict(git_commit="beef"), dict(git_commit=_DROP25),
                  dict(tracker="other")]
    for i, over in enumerate(over_cases):
        for which in (0, 1):
            q = list(p)
            src = q[which]
            if mode == "G-0058" or which == 0:
                q[which] = f.d10(0.3 if which == 0 else 0.5, visible=vis, name=f"m{i}_{which}.csv", **over)
            else:
                q[which] = f.lkfile(visible=vis, name=f"m{i}_{which}.csv", **over)
            assert f.run(mode, q) == [bad], (over, which, src)
    for over in (dict(light_dets_sha256=dict(f.rt)), dict(light_dets_sha256=_DROP25)):
        assert f.run(mode, [f.d10(0.3, visible=vis, name="l.csv", **over), p[1]]) == [bad], over
    assert f.run(mode, [f.d10(0.3, visible=vis, name="g.csv", git_commit=""), p[1]]) == [bad]
    Path(str(p[1]) + ".meta.json").unlink()
    assert f.run(mode, p) == [bad]
    Path(str(p[1]) + ".meta.json").write_text("not json")
    assert f.run(mode, p) == [bad]
    if mode != "G-0058":   # the LK arm must be lk, the D10 arm light
        assert f.run(mode, [p[0], f.d10(0.3, visible=vis, name="lkl.csv")]) == [bad]


@pytest.mark.parametrize("mode,bad", _GATE25)
def test_d25_seq_set_and_phases(tmp_path, mode, bad):
    f = Fx25(tmp_path / "a", csv_seqs=_UIDS25[:-1])   # 39 uids in the CSVs, 40 in the manifests
    assert f.run(mode, f.gate_paths(mode)) == [bad]
    f = Fx25(tmp_path / "b", csv_seqs=_UIDS25[:-1] + ["uid_vid_99999"])
    assert f.run(mode, f.gate_paths(mode)) == [bad]
    f = Fx25(tmp_path / "c", seqs=_UIDS25[:-1])   # a consistent 39-uid world: not the 40 gate videos
    assert f.run(mode, f.gate_paths(mode)) == [bad]
    f = Fx25(tmp_path / "d")
    p = f.gate_paths(mode)
    rows = _rows19(f.vals[0.3], "stride12", 12, drop=(_UIDS25[3], 11))
    p0 = f.meta(write(tmp_path / "d/miss.csv", rows), "light", 0.3, mode == "G-0057")
    assert f.run(mode, [p0, p[1]]) == [bad]
    if mode != "G-0058":
        rows = _rows19(f.lk[8], "stride8", 8, drop=(_UIDS25[2], 7)) + _rows19(f.lk[12], "stride12", 12)
        p1 = f.meta(write(tmp_path / "d/lkmiss.csv", rows), "lk", None, mode == "G-0057")
        assert f.run(mode, [p[0], p1]) == [bad]


@pytest.mark.parametrize("how", ["absent", "dup", "bad_uid", "41", "blank_only"])
def test_d25_videos_list_problems_are_sentinel(tmp_path, how):
    f = Fx25(tmp_path)
    p = {m: f.gate_paths(m) for m, _ in _GATE25}
    lines = list(reversed(_UIDS25))
    if how == "absent":
        f.videos.unlink()
    else:
        if how == "dup":
            lines[5] = lines[6]
        elif how == "bad_uid":
            lines[5] = "uid_vid_1"
        elif how == "41":
            lines.append("uid_vid_99999")
        elif how == "blank_only":
            lines = [""]
        f.videos.write_text("".join(x + "\n" for x in lines))
    for m, b in _GATE25:
        assert f.run(m, p[m]) == [b], (how, m)


@pytest.mark.parametrize("how", ["absent", "no_keyframes", "two_keyframes", "drop_kf", "drop_kfv", "drop_full",
                                 "no_dropped", "junk", "dup", "dev_paths", "d24_paths", "kf_sha_differs",
                                 "kfv_sha_differs", "keyframes_sha_differs", "binary_mode"])
def test_d25_gt_manifest_problems_are_sentinel(tmp_path, how):
    f = Fx25(tmp_path)
    p = {m: f.gate_paths(m) for m, _ in _GATE25}
    lines = f.write_gt()
    i_kf = next(i for i, x in enumerate(lines) if "_kf/" in x)
    i_kfv = next(i for i, x in enumerate(lines) if "_kfv/uid" in x)
    i_key = next(i for i, x in enumerate(lines) if x.endswith("keyframes.json"))
    if how == "absent":
        f.gt.unlink()
    else:
        if how == "no_keyframes":
            del lines[i_key]
        elif how == "two_keyframes":
            lines.append("e" * 64 + lines[i_key][64:])
        elif how == "drop_kf":
            del lines[i_kf]
        elif how == "drop_kfv":
            del lines[i_kfv]
        elif how == "drop_full":
            del lines[0]
        elif how == "no_dropped":
            lines = [x for x in lines if not x.endswith("dropped.json")]
        elif how == "junk":
            lines.append("junk")
        elif how == "dup":
            lines.append(lines[i_kf])
        elif how == "dev_paths":
            lines = [x.replace("personpath22_d25", "personpath22_d25dev") for x in lines]
        elif how == "d24_paths":
            lines = [x.replace("personpath22_d25", "personpath22") for x in lines]
        elif how == "kf_sha_differs":
            lines[i_kf] = "0" * 64 + lines[i_kf][64:]
        elif how == "kfv_sha_differs":
            lines[i_kfv] = "0" * 64 + lines[i_kfv][64:]
        elif how == "keyframes_sha_differs":
            lines[i_key] = "0" * 64 + lines[i_key][64:]
        elif how == "binary_mode":
            lines = [x[:64] + " *" + x[66:] for x in lines]
        f.write_gt(lines)
    for m, b in _GATE25:
        got = f.run(m, p[m])
        if (how == "kfv_sha_differs" and m != "G-0057") or (how == "kf_sha_differs" and m == "G-0057"):
            assert got != [b], (how, m)   # only the tree the mode scores against enters
        else:
            assert got == [b], (how, m)


@pytest.mark.parametrize("which", ["rt", "light"])
@pytest.mark.parametrize("how", ["absent", "drop", "extra", "dup", "dev_tree", "d24_tree", "sha_differs"])
def test_d25_cache_manifest_problems_are_sentinel(tmp_path, which, how):
    f = Fx25(tmp_path)
    p = {m: f.gate_paths(m) for m, _ in _GATE25}
    path, sha, d = (f.man, f.rt, "dets_rtdetr") if which == "rt" else (f.lman, f.light, "dets_light")
    lines = [f"{sha[q]}  runs/{d}/pp22_d25/{q}.npz" for q in sorted(_UIDS25)]
    if how == "drop":
        lines = lines[1:]
    elif how == "extra":
        lines.append(f"{'f' * 64}  runs/{d}/pp22_d25/uid_vid_99999.npz")
    elif how == "dup":
        lines.append(lines[0])
    elif how == "dev_tree":
        lines = [x.replace("/pp22_d25/", "/pp22_d25dev/") for x in lines]
    elif how == "d24_tree":
        lines = [x.replace("/pp22_d25/", "/pp22/") for x in lines]
    elif how == "sha_differs":
        lines[5] = "e" * 64 + lines[5][64:]
    path.write_text("".join(x + "\n" for x in lines))
    if how == "absent":
        path.unlink()
    for m, b in _GATE25:
        assert f.run(m, p[m]) == [b], (which, how, m)


def test_d25_cli(tmp_path, monkeypatch, capsys):
    import sdb.gate_stats as gs
    f = Fx25(tmp_path)
    for name, attr in (("videos", "D25_GATE_VIDEOS"), ("gt", "D25_GATE_GT"), ("man", "D25_MANIFEST"),
                       ("lman", "D25_LIGHT_MANIFEST"), ("configs", "D25_CONFIGS")):
        monkeypatch.setattr(gs, attr, getattr(f, name))
    for mode, _ in _GATE25:
        p = [str(x) for x in f.gate_paths(mode, 0.6)]
        assert main([mode, *p, "--det-score", "0.6", "--light-score", "0.6"]) == 0
        assert capsys.readouterr().out.strip() == repr(f.run(mode, [Path(x) for x in p], 0.6)[0])
        for bad_args in ([*p, "--light-score", "0.6"],                      # no --det-score
                         [*p, "--det-score", "0.6"],                        # no --light-score
                         [*p, "--det-score", "0.5", "--light-score", "0.6"],
                         [*p, "--det-score", "0.6", "--light-score", "0.45"],
                         [p[0], "--det-score", "0.6", "--light-score", "0.6"]):
            with pytest.raises(SystemExit) as e:
                main([mode, *bad_args])
            assert e.value.code == 2, (mode, bad_args)
    with pytest.raises(SystemExit) as e:   # G-0058 is withdrawn at pin 0.5
        main(["G-0058", str(f.d10(0.5)), str(f.d10(0.5, name="r.csv")), "--det-score", "0.6", "--light-score", "0.5"])
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:   # --light-score only for the D25 gate modes
        main(["G-0053", str(f.d10(0.6)), str(f.lkfile()), "--det-score", "0.6", "--light-score", "0.6"])
    assert e.value.code == 2
    capsys.readouterr()
    monkeypatch.setattr(gs, "D25_GATE_GT", tmp_path / "absent")   # default GT manifest missing: sentinel
    p = [str(x) for x in f.gate_paths("G-0056", 0.6)]
    assert main(["G-0056", *p, "--det-score", "0.6", "--light-score", "0.6"]) == 0
    assert capsys.readouterr().out.strip() == repr(-1e9)


# pin-d25: five dev D10 CSVs (stride12, 12 phases), thresholds 0.3 .. 0.7 in order

def _sweep25(f, means=(40.0, 41.0, 43.0, 42.0, 39.0)):
    out = []
    for t, mu in zip((0.3, 0.4, 0.5, 0.6, 0.7), means):
        vals = {q: {"HOTA": [mu + (i - 5.5) * 0.1 + j * 0.01 for i in range(12)], "IDSW": [0.0] * 12}
                for j, q in enumerate(f.seqs)}
        for j, q in enumerate(f.seqs):   # zero-mean offsets across uids keep the means exact
            vals[q]["HOTA"] = [h - j * 0.01 + (0.01 * (len(f.seqs) - 1) / 2) for h in vals[q]["HOTA"]]
        f.vals[t] = vals
        out.append(f.d10(t))
    return out


def _pin25(f, paths, capsys):
    import sdb.gate_stats as gs
    try:
        mp = pytest.MonkeyPatch()
        for name, attr in (("videos", "D25_DEV_VIDEOS"), ("gt", "D25_DEV_GT"), ("man", "D25_DEV_MANIFEST"),
                           ("lman", "D25_DEV_LIGHT_MANIFEST"), ("configs", "D25_CONFIGS")):
            mp.setattr(gs, attr, getattr(f, name))
        rc = main(["pin-d25", *map(str, paths)])
    except SystemExit as e:
        rc = e.code
    finally:
        mp.undo()
    c = capsys.readouterr()
    return rc, c.out.strip().splitlines(), c.err


def test_pin_d25_prints_means_and_pin(tmp_path, capsys):
    f = Fx25(tmp_path, dev=True)
    paths = _sweep25(f)
    rc, out, err = _pin25(f, paths, capsys)
    assert rc == 0 and len(out) == 6, err
    for line, t in zip(out, (0.3, 0.4, 0.5, 0.6, 0.7)):
        want = float(np.mean([np.mean(f.vals[t][q]["HOTA"]) for q in sorted(f.seqs)]))
        assert line == f"light_score={t!r} mean_hota={want!r}"
    assert out[-1] == "pin=0.5"


@pytest.mark.parametrize("means,want", [((1.0, 2.0, 2.0, 1.0, 0.0), "0.5"),     # tie 0.4 / 0.5 -> 0.5
                                        ((0.0, 1.0, 0.0, 1.0, 1.0), "0.4"),     # tie 0.4 / 0.6 / 0.7: nearest 0.5,
                                        ((3.0, 1.0, 0.0, 2.0, 3.0), "0.3"),     # tie 0.3 / 0.7: equidistant -> lower
                                        ((0.0, 0.0, 0.0, 5.0, 5.0), "0.6"),     # tie 0.6 / 0.7 -> 0.6
                                        ((5.0, 5.0, 1.0, 1.0, 1.0), "0.4"),
                                        ((0.0,) * 5, "0.5"),
                                        ((1.0, 2.0, 3.0, 4.0, 5.0), "0.7"),
                                        ((5.0, 4.0, 3.0, 2.0, 1.0), "0.3")])
def test_pin_d25_tie_rule_nearest_0_5(tmp_path, capsys, means, want):
    f = Fx25(tmp_path, dev=True)
    rc, out, err = _pin25(f, _sweep25(f, means), capsys)
    assert rc == 0 and out[-1] == f"pin={want}", (err, out)


def test_pin_d25_rejects_bad_inputs(tmp_path, capsys):
    f = Fx25(tmp_path, dev=True)
    paths = _sweep25(f)
    assert _pin25(f, paths, capsys)[0] == 0
    assert _pin25(f, paths[:4], capsys)[0] == 2
    assert _pin25(f, paths + paths[:1], capsys)[0] == 2
    assert _pin25(f, [paths[1], paths[0], *paths[2:]], capsys)[0] == 2   # config sha != position's threshold

    def variant(name, visible=False, rows=None, **over):
        p = f.d10(0.5, visible=visible, name=f"{name}.csv", **over)
        if rows is not None:
            write(p, rows)
        return _pin25(f, [*paths[:2], p, *paths[3:]], capsys)[0]

    assert variant("ok") == 0
    assert variant("vis", visible=True) == 2   # scored against the visible tree
    assert variant("ds", det_score=0.5) == 2
    assert variant("trk", tracker="lk") == 2
    assert variant("cfg", carrier_config_sha256="0" * 64) == 2
    assert variant("rt", dets_sha256=dict(f.rt, **{f.seqs[0]: "a" * 64})) == 2
    assert variant("li", light_dets_sha256=dict(f.rt)) == 2
    assert variant("kf", eval_frames_sha256="0" * 64) == 2
    assert variant("gc", git_commit="beef") == 2
    assert variant("s17", rows=_rows19({q: f.vals[0.5][q] for q in f.seqs[:-1]}, "stride12", 12)) == 2
    assert variant("ph", rows=_rows19(f.vals[0.5], "stride12", 12, drop=(f.seqs[2], 4))) == 2
    assert _pin25(f, [*paths[:2], tmp_path / "absent.csv", *paths[3:]], capsys)[0] == 2
    Path(str(paths[4]) + ".meta.json").unlink()
    assert _pin25(f, paths, capsys)[0] == 2
    g = Fx25(tmp_path / "gate")   # the gate GT manifest / trees are not the dev ones
    gp = _sweep25(g)
    rc, _, err = _pin25(g, gp, capsys)
    assert rc == 2
    with pytest.raises(SystemExit) as e:
        main(["pin-d25", *map(str, paths), "--light-score", "0.5"])
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        main(["pin-d25", *map(str, paths), "--det-score", "0.6"])
    assert e.value.code == 2


# ---- D26: G-0059..G-0061 (MOTSynth, 40 seqs read from the videos list at evaluation, every-frame scoring) ----

_SEQS26 = [f"ms{n:03d}" for n in range(200, 280, 2)]   # 40 stand-in MOTSynth seqs
_GATE26 = (("G-0059", -1e9), ("G-0060", 1e9), ("G-0061", -1e9))
_CARRIER26 = Path(__file__).resolve().parents[1] / "configs/d10_attempt01.json"
_DROP26 = object()


class Fx26:
    """Every input of one D26 gate evaluation in a temp dir: videos list (sample order), GT manifest
    (40 gt lines + keyframes.json), RT-DETR and light manifests, the D10 and LK CSVs with metas."""

    def __init__(self, d: Path, seqs=None, csv_seqs=None):
        self.d = d
        d.mkdir(parents=True, exist_ok=True)
        self.seqs = list(_SEQS26 if seqs is None else seqs)
        self.videos = d / "videos.txt"
        self.videos.write_text("".join(q + "\n" for q in reversed(self.seqs)))
        self.gtsha = {q: _hl25.sha256(f"gt:{q}".encode()).hexdigest() for q in self.seqs}
        self.kfsha = _hl25.sha256(b"keyframes motsynth").hexdigest()
        self.write_gt()
        self.rt = {q: _hl25.sha256(f"rt:{q}".encode()).hexdigest() for q in self.seqs}
        self.light = {q: _hl25.sha256(f"light:{q}".encode()).hexdigest() for q in self.seqs}
        self.man = d / "rtdetr.sha256"
        self.man.write_text("".join(f"{self.rt[q]}  runs/dets_rtdetr/motsynth/{q}.npz\n" for q in sorted(self.seqs)))
        self.lman = d / "light.sha256"
        self.lman.write_text("".join(f"{self.light[q]}  runs/dets_light/motsynth/{q}.npz\n"
                                     for q in sorted(self.seqs)))
        cs = self.seqs if csv_seqs is None else csv_seqs
        self.d10v = _vals19(3100, 12, cs)
        self.lk = {k: _vals19(3200 + k, k, cs) for k in (4, 8, 12, 16)}
        self.every = _vals19(3300, 1, cs)
        self.cand = self.d10file()
        self.base = self.lkfile()

    def gt_lines(self):
        return ([f"{self.gtsha[q]}  data/motsynth/{q}/gt/gt.txt" for q in sorted(self.seqs)]
                + [f"{self.kfsha}  data/motsynth/keyframes.json"])

    def write_gt(self, lines=None):
        self.gt = self.d / "gt.sha256"
        self.gt.write_text("".join(x + "\n" for x in (self.gt_lines() if lines is None else lines)))

    def meta(self, path, trk, **over):
        m = {"tracker": trk, "det_score": 0.6, "dets_sha256": dict(self.rt), "argv": [], "config_sha256": None,
             "git_commit": "c0ffee", "eval_frames_sha256": self.kfsha, "eval_gt_sha256": dict(self.gtsha)}
        if trk == "light":
            m["carrier_config_sha256"] = _hl25.sha256(_CARRIER26.read_bytes()).hexdigest()
            m["light_dets_sha256"] = dict(self.light)
        for k, v in over.items():
            if v is _DROP26:
                m.pop(k, None)
            else:
                m[k] = v
        Path(str(path) + ".meta.json").write_text(_json23.dumps(m))
        return path

    def d10file(self, name="d10.csv", rows=None, trk="light", **over):
        p = write(self.d / name, _rows19(self.d10v, "stride12", 12) if rows is None else rows)
        return self.meta(p, trk, **over)

    def lk_rows(self):
        rows = [dict(r, phase=-1) for r in _rows19(self.every, "every", 1)]
        for k in (4, 8, 12, 16):
            rows += _rows19(self.lk[k], f"stride{k}", k)
        return rows

    def lkfile(self, name="lk.csv", rows=None, trk="lk", **over):
        p = write(self.d / name, self.lk_rows() if rows is None else rows)
        return self.meta(p, trk, **over)

    def paths(self, mode):
        return [self.cand, self.base] if mode != "G-0061" else [self.base]

    def run(self, mode, paths=None, det=0.6):
        return compute(mode, self.paths(mode) if paths is None else paths, det_score=det, videos=self.videos,
                       gt_manifest=self.gt, manifest=self.man, light_manifest=self.lman)


def _hand26(d):
    """The gate statistic written out: 10000 means of 40 draws (seed 20261218), their 2.5th percentile."""
    idx = np.random.default_rng(20261218).integers(0, 40, (10000, 40))
    return float(np.percentile(d[idx].mean(axis=1), 2.5))


def test_d26_constants():
    import sdb.gate_stats as gs
    root = Path(gs.__file__).resolve().parents[1]
    assert gs.SEED_D26 == 20261218 and gs.D26_DET_SCORE == 0.6 and gs.D26_N == 40
    assert gs.D26_GATES == {"G-0059": BAD, "G-0060": gs.BAD_HI, "G-0061": BAD}
    assert gs.D26_VIDEOS == root / "data_manifest/d26_motsynth_videos.txt"
    assert gs.D26_GT == root / "data_manifest/d26_motsynth_gt.sha256"
    assert gs.D26_MANIFEST == root / "data_manifest/d26_motsynth_rtdetr.sha256"
    assert gs.D26_LIGHT_MANIFEST == root / "data_manifest/d26_motsynth_light.sha256"
    assert gs.D26_CARRIER == root / "configs/d10_attempt01.json"
    # D24 / D25 untouched
    assert gs.SEED_D24 == 20261209 and gs.SEED_D25 == 20261210
    assert gs.D24_GATES == {"G-0053": BAD, "G-0054": gs.BAD_HI, "G-0055": BAD}
    assert gs.D25_GATES == {"G-0056": BAD, "G-0057": BAD, "G-0058": BAD}


def test_d26_values_equal_hand_computation(tmp_path):
    f = Fx26(tmp_path)
    q = sorted(_SEQS26)
    dh = np.array([sum(f.d10v[s]["HOTA"]) / 12 - sum(f.lk[8][s]["HOTA"]) / 8 for s in q])
    di = np.array([sum(f.d10v[s]["IDSW"]) / 12 - sum(f.lk[8][s]["IDSW"]) / 8 for s in q])
    d8 = np.array([sum(f.lk[8][s]["HOTA"]) / 8 - sum(f.lk[12][s]["HOTA"]) / 12 for s in q])
    assert f.run("G-0059") == [pytest.approx(_hand26(dh), abs=1e-9)]
    assert f.run("G-0060") == [pytest.approx(sum(di) / 40, abs=1e-9)]
    assert f.run("G-0061") == [pytest.approx(_hand26(d8), abs=1e-9)]
    other = np.random.default_rng(20261209).integers(0, 40, (10000, 40))   # D24's seed gives another value
    assert _hand26(dh) != pytest.approx(float(np.percentile(dh[other].mean(1), 2.5)))


def test_d26_constant_difference_is_exact(tmp_path):
    """Every seq's D10 phases = its LK stride8 phases - 0.25: every resample mean is -0.25."""
    f = Fx26(tmp_path)
    f.d10v = {s: {"HOTA": [float(np.mean(f.lk[8][s]["HOTA"])) - 0.25] * 12,
                  "IDSW": [float(np.mean(f.lk[8][s]["IDSW"])) + 2.0] * 12} for s in f.seqs}
    f.cand = f.d10file()
    assert f.run("G-0059") == [pytest.approx(-0.25, abs=1e-9)]
    assert f.run("G-0060") == [pytest.approx(2.0, abs=1e-9)]


@pytest.mark.parametrize("mode,bad", _GATE26)
def test_d26_scores_and_arguments(tmp_path, mode, bad):
    f = Fx26(tmp_path)
    p = f.paths(mode)
    assert f.run(mode) != [bad]
    for det in (None, 0.5, 0.6000001, True, "0.6"):
        assert f.run(mode, det=det) == [bad], det
    assert f.run(mode, paths=p + p[:1]) == [bad] and f.run(mode, paths=[]) == [bad]
    if mode != "G-0061":
        assert f.run(mode, paths=p[::-1]) == [bad] and f.run(mode, paths=p[:1]) == [bad]
    else:
        assert f.run(mode, paths=[f.cand]) == [bad]   # a D10 file as the LK file


@pytest.mark.parametrize("mode,bad", _GATE26)
def test_d26_meta_checks(tmp_path, mode, bad):
    f = Fx26(tmp_path)
    assert f.run(mode) != [bad]
    over_cases = [dict(det_score=0.5), dict(det_score=True), dict(det_score=_DROP26),
                  dict(dets_sha256=_DROP26), dict(dets_sha256=dict(f.rt, **{_SEQS26[1]: "0" * 64})),
                  dict(eval_frames_sha256="0" * 64), dict(eval_frames_sha256=_DROP26),
                  dict(eval_frames_sha256=None),
                  dict(eval_gt_sha256=None), dict(eval_gt_sha256=_DROP26),
                  dict(eval_gt_sha256={q: _hl25.sha256(f"other:{q}".encode()).hexdigest() for q in _SEQS26}),
                  dict(eval_gt_sha256=dict(f.gtsha, **{_SEQS26[7]: "1" * 64})),
                  dict(eval_gt_sha256={q: v for q, v in f.gtsha.items() if q != _SEQS26[0]}),
                  dict(git_commit="beef"), dict(git_commit=_DROP26), dict(tracker="other")]
    for i, over in enumerate(over_cases):
        for which in ((0, 1) if mode != "G-0061" else (0,)):
            q = f.paths(mode)
            if mode != "G-0061" and which == 0:
                q[0] = f.d10file(name=f"m{i}.csv", **over)
            else:
                q[which] = f.lkfile(name=f"m{i}_{which}.csv", **over)
            got = f.run(mode, paths=q)
            if mode == "G-0061" and over in (dict(git_commit="beef"),):
                assert got != [bad]   # one meta: any non-empty commit
            else:
                assert got == [bad], (over, which)
    if mode != "G-0061":
        for over in (dict(light_dets_sha256=dict(f.rt)), dict(light_dets_sha256=_DROP26),
                     dict(carrier_config_sha256="0" * 64), dict(carrier_config_sha256=_DROP26),
                     dict(git_commit=""), dict(git_commit=None)):
            assert f.run(mode, paths=[f.d10file(name="l.csv", **over), f.base]) == [bad], over
        assert f.run(mode, paths=[f.cand, f.lkfile(name="lkl.csv", trk="light")]) == [bad]
        assert f.run(mode, paths=[f.d10file(name="d10lk.csv", trk="lk"), f.base]) == [bad]
    for c in ("", None):
        assert f.run(mode, paths=[f.d10file(name="gc.csv", git_commit=c), f.lkfile(name="gc_lk.csv", git_commit=c)]
                     if mode != "G-0061" else [f.lkfile(name="gc_lk.csv", git_commit=c)]) == [bad], c
    Path(str(f.base) + ".meta.json").unlink()
    assert f.run(mode) == [bad]
    Path(str(f.base) + ".meta.json").write_text("not json")
    assert f.run(mode) == [bad]


@pytest.mark.parametrize("mode,bad", _GATE26)
def test_d26_carrier_config_is_d10_attempt01(tmp_path, monkeypatch, mode, bad):
    import sdb.gate_stats as gs
    f = Fx26(tmp_path)
    assert f.run(mode) != [bad]
    other = tmp_path / "other.json"
    other.write_text('{"light_score": 0.4}\n')
    monkeypatch.setattr(gs, "D26_CARRIER", other)
    got = f.run(mode)
    assert got == [bad] if mode != "G-0061" else got != [bad]
    monkeypatch.setattr(gs, "D26_CARRIER", tmp_path / "absent.json")
    got = f.run(mode)
    assert got == [bad] if mode != "G-0061" else got != [bad]


@pytest.mark.parametrize("mode,bad", _GATE26)
def test_d26_seq_set_and_phases(tmp_path, mode, bad):
    f = Fx26(tmp_path / "a", csv_seqs=_SEQS26[:-1])   # 39 seqs in the CSVs, 40 in the manifests
    assert f.run(mode) == [bad]
    f = Fx26(tmp_path / "b", csv_seqs=_SEQS26[:-1] + ["ms999"])
    assert f.run(mode) == [bad]
    f = Fx26(tmp_path / "c", seqs=_SEQS26[:-1])   # a consistent 39-seq world: not 40
    assert f.run(mode) == [bad]
    f = Fx26(tmp_path / "e", seqs=_SEQS26 + ["ms999"])   # a consistent 41-seq world
    assert f.run(mode) == [bad]
    f = Fx26(tmp_path / "d")
    if mode != "G-0061":
        miss = f.d10file(name="miss.csv", rows=_rows19(f.d10v, "stride12", 12, drop=(_SEQS26[3], 11)))
        assert f.run(mode, paths=[miss, f.base]) == [bad]
    rows = [r for r in f.lk_rows() if not (r["schedule"] == "stride8" and r["seq"] == _SEQS26[2]
                                            and r["phase"] == 7)]
    assert f.run(mode, paths=[*f.paths(mode)[:-1], f.lkfile(name="lk8miss.csv", rows=rows)]) == [bad]
    if mode == "G-0061":
        rows = [r for r in f.lk_rows() if not (r["schedule"] == "stride12" and r["seq"] == _SEQS26[4]
                                                and r["phase"] == 0)]
        assert f.run(mode, paths=[f.lkfile(name="lk12miss.csv", rows=rows)]) == [bad]


@pytest.mark.parametrize("how", ["absent", "dup", "bad_name_uid", "bad_name_4digits", "bad_name_short", "39", "41",
                                 "blank_only", "csv_style"])
def test_d26_videos_list_problems_are_sentinel(tmp_path, how):
    f = Fx26(tmp_path)
    lines = list(reversed(_SEQS26))
    if how == "absent":
        f.videos.unlink()
    else:
        if how == "dup":
            lines[5] = lines[6]
        elif how == "bad_name_uid":
            lines[5] = "uid_vid_00005"
        elif how == "bad_name_4digits":
            lines[5] = "ms0051"
        elif how == "bad_name_short":
            lines[5] = "ms51"
        elif how == "39":
            lines = lines[:-1]
        elif how == "41":
            lines.append("ms999")
        elif how == "blank_only":
            lines = [""]
        elif how == "csv_style":
            lines[5] = lines[5] + ",1"
        f.videos.write_text("".join(x + "\n" for x in lines))
    for m, b in _GATE26:
        assert f.run(m) == [b], (how, m)


@pytest.mark.parametrize("how", ["absent", "extra_gt_line", "extra_frames_line", "extra_seqinfo_line", "missing_gt",
                                 "no_keyframes", "two_keyframes", "dup_gt", "other_tree", "d24_tree", "junk",
                                 "binary_mode", "dot_path", "keyframes_sha_differs", "gt_sha_differs"])
def test_d26_gt_manifest_problems_are_sentinel(tmp_path, how):
    f = Fx26(tmp_path)
    lines = f.gt_lines()
    if how == "extra_gt_line":   # a 41st gt line, of a seq not in the list
        lines.insert(3, f"{'e' * 64}  data/motsynth/ms999/gt/gt.txt")
    elif how == "extra_frames_line":
        lines.append(f"{'e' * 64}  data/motsynth/{_SEQS26[0]}/img1/00000001.jpg")
    elif how == "extra_seqinfo_line":
        lines.append(f"{'e' * 64}  data/motsynth/{_SEQS26[0]}/seqinfo.ini")
    elif how == "missing_gt":
        lines = lines[1:]
    elif how == "no_keyframes":
        lines = lines[:-1]
    elif how == "two_keyframes":
        lines.append(lines[-1])
    elif how == "dup_gt":
        lines.append(lines[0])
    elif how == "other_tree":
        lines = [x.replace("data/motsynth/", "data/motsynth_kf/") for x in lines]
    elif how == "d24_tree":
        lines = [x.replace("data/motsynth/", "data/personpath22/") for x in lines]
    elif how == "junk":
        lines.append("hello")
    elif how == "binary_mode":
        lines[0] = lines[0][:64] + " *" + lines[0][66:]
    elif how == "dot_path":
        lines[0] = lines[0][:66] + "./" + lines[0][66:]
    elif how == "keyframes_sha_differs":   # well-formed, but not what the metas name
        lines[-1] = "1" * 64 + lines[-1][64:]
    elif how == "gt_sha_differs":
        lines[9] = "2" * 64 + lines[9][64:]
    f.write_gt(lines)
    if how == "absent":
        f.gt.unlink()
    for m, b in _GATE26:
        assert f.run(m) == [b], (how, m)


@pytest.mark.parametrize("which", ["rt", "light"])
@pytest.mark.parametrize("how", ["absent", "drop", "extra", "dup", "other_tree", "d24_tree", "sha_differs"])
def test_d26_cache_manifest_problems_are_sentinel(tmp_path, which, how):
    f = Fx26(tmp_path)
    p, sha, kind = (f.man, f.rt, "dets_rtdetr") if which == "rt" else (f.lman, f.light, "dets_light")
    lines = [f"{sha[q]}  runs/{kind}/motsynth/{q}.npz" for q in sorted(_SEQS26)]
    if how == "drop":
        lines = lines[1:]
    elif how == "extra":
        lines.append(f"{'f' * 64}  runs/{kind}/motsynth/ms999.npz")
    elif how == "dup":
        lines.append(lines[0])
    elif how == "other_tree":
        lines[3] = lines[3].replace("/motsynth/", "/motsynth_check/")
    elif how == "d24_tree":
        lines = [x.replace("/motsynth/", "/pp22/") for x in lines]
    elif how == "sha_differs":
        lines[5] = "e" * 64 + lines[5][64:]
    p.write_text("".join(x + "\n" for x in lines))
    if how == "absent":
        p.unlink()
    for m, b in _GATE26:
        got = f.run(m)
        if which == "light" and m == "G-0061":
            assert got != [b], how   # G-0061 reads the LK file only; the light manifest does not enter
        else:
            assert got == [b], (how, m)


def test_d26_cli(tmp_path, monkeypatch, capsys):
    import sdb.gate_stats as gs
    f = Fx26(tmp_path)
    for name, attr in (("videos", "D26_VIDEOS"), ("gt", "D26_GT"), ("man", "D26_MANIFEST"),
                       ("lman", "D26_LIGHT_MANIFEST")):
        monkeypatch.setattr(gs, attr, getattr(f, name))
    for mode, _ in _GATE26:
        p = [str(x) for x in f.paths(mode)]
        assert main([mode, *p, "--det-score", "0.6"]) == 0
        assert capsys.readouterr().out.strip() == repr(f.run(mode)[0])
        for bad_args in (p, [*p, "--det-score", "0.5"], [*p, "--det-score", "0.6", "--light-score", "0.5"]):
            with pytest.raises(SystemExit) as e:
                main([mode, *bad_args])
            assert e.value.code == 2, (mode, bad_args)
    for mode, csvs in (("G-0059", [f.base]), ("G-0060", [f.cand, f.base, f.base]), ("G-0061", [f.cand, f.base])):
        with pytest.raises(SystemExit) as e:
            main([mode, *map(str, csvs), "--det-score", "0.6"])
        assert e.value.code == 2, mode
    capsys.readouterr()
    monkeypatch.setattr(gs, "D26_VIDEOS", tmp_path / "absent")   # default list missing: sentinel
    assert main(["G-0059", str(f.cand), str(f.base), "--det-score", "0.6"]) == 0
    assert capsys.readouterr().out.strip() == repr(-1e9)
    assert main(["G-0060", str(f.cand), str(f.base), "--det-score", "0.6"]) == 0
    assert capsys.readouterr().out.strip() == repr(1e9)


def test_d26_gt_manifest_parser_for_the_script(tmp_path):
    """The parser scripts/d26_motsynth.sh calls before any cache: a data prefix (the smoke tree) and n=None."""
    import sdb.gate_stats as gs
    f = Fx26(tmp_path)
    seqs = gs._d26_videos(f.videos)
    assert seqs == sorted(_SEQS26) and gs._d26_videos(f.videos, 40) == seqs and gs._d26_videos(f.videos, 39) is None
    got = gs._d26_gt_manifest(f.gt, seqs)
    assert got == {"keyframes": f.kfsha, "gt": f.gtsha}
    assert gs._d26_gt_manifest(f.gt, seqs, "runs/scratch/ms_smoke") is None
    smoke = tmp_path / "smoke.sha256"
    smoke.write_text(f"{'a' * 64}  runs/scratch/ms_smoke/ms106/gt/gt.txt\n{'b' * 64}  runs/scratch/ms_smoke/keyframes.json\n"
                     f"{'c' * 64}  runs/scratch/ms_smoke/ms174/gt/gt.txt\n")
    v = tmp_path / "v.txt"
    v.write_text("ms174\nms106\n")
    assert gs._d26_videos(v, None) == ["ms106", "ms174"] and gs._d26_videos(v) is None
    assert gs._d26_gt_manifest(smoke, ["ms106", "ms174"], "runs/scratch/ms_smoke") == {
        "keyframes": "b" * 64, "gt": {"ms106": "a" * 64, "ms174": "c" * 64}}
    assert gs._d26_gt_manifest(smoke, ["ms106"], "runs/scratch/ms_smoke") is None


# ---- D27: G-0062..G-0064 (Caltech, 40 seqs read from the videos list at evaluation, every-frame scoring) ----

_SEQS27 = [f"c{n // 10:02d}_V{n:03d}" for n in range(0, 80, 2)]   # 40 stand-in Caltech seqs
_GATE27 = (("G-0062", -1e9), ("G-0063", 1e9), ("G-0064", -1e9))
_CARRIER27 = Path(__file__).resolve().parents[1] / "configs/d10_attempt01.json"
_DROP27 = object()


class Fx27:
    """Every input of one D27 gate evaluation in a temp dir: videos list (sample order), GT manifest
    (40 gt lines + keyframes.json), RT-DETR and light manifests, the D10 and LK CSVs with metas."""

    def __init__(self, d: Path, seqs=None, csv_seqs=None):
        self.d = d
        d.mkdir(parents=True, exist_ok=True)
        self.seqs = list(_SEQS27 if seqs is None else seqs)
        self.videos = d / "videos.txt"
        self.videos.write_text("".join(q + "\n" for q in reversed(self.seqs)))
        self.gtsha = {q: _hl25.sha256(f"gt:{q}".encode()).hexdigest() for q in self.seqs}
        self.kfsha = _hl25.sha256(b"keyframes caltech").hexdigest()
        self.write_gt()
        self.rt = {q: _hl25.sha256(f"rt:{q}".encode()).hexdigest() for q in self.seqs}
        self.light = {q: _hl25.sha256(f"light:{q}".encode()).hexdigest() for q in self.seqs}
        self.man = d / "rtdetr.sha256"
        self.man.write_text("".join(f"{self.rt[q]}  runs/dets_rtdetr/caltech/{q}.npz\n" for q in sorted(self.seqs)))
        self.lman = d / "light.sha256"
        self.lman.write_text("".join(f"{self.light[q]}  runs/dets_light/caltech/{q}.npz\n"
                                     for q in sorted(self.seqs)))
        cs = self.seqs if csv_seqs is None else csv_seqs
        self.d10v = _vals19(3100, 12, cs)
        self.lk = {k: _vals19(3200 + k, k, cs) for k in (4, 8, 12, 16)}
        self.every = _vals19(3300, 1, cs)
        self.cand = self.d10file()
        self.base = self.lkfile()

    def gt_lines(self):
        return ([f"{self.gtsha[q]}  data/caltech/{q}/gt/gt.txt" for q in sorted(self.seqs)]
                + [f"{self.kfsha}  data/caltech/keyframes.json"])

    def write_gt(self, lines=None):
        self.gt = self.d / "gt.sha256"
        self.gt.write_text("".join(x + "\n" for x in (self.gt_lines() if lines is None else lines)))

    def meta(self, path, trk, **over):
        m = {"tracker": trk, "det_score": 0.6, "dets_sha256": dict(self.rt), "argv": [], "config_sha256": None,
             "git_commit": "c0ffee", "eval_frames_sha256": self.kfsha, "eval_gt_sha256": dict(self.gtsha)}
        if trk == "light":
            m["carrier_config_sha256"] = _hl25.sha256(_CARRIER27.read_bytes()).hexdigest()
            m["light_dets_sha256"] = dict(self.light)
        for k, v in over.items():
            if v is _DROP27:
                m.pop(k, None)
            else:
                m[k] = v
        Path(str(path) + ".meta.json").write_text(_json23.dumps(m))
        return path

    def d10file(self, name="d10.csv", rows=None, trk="light", **over):
        p = write(self.d / name, _rows19(self.d10v, "stride12", 12) if rows is None else rows)
        return self.meta(p, trk, **over)

    def lk_rows(self):
        rows = [dict(r, phase=-1) for r in _rows19(self.every, "every", 1)]
        for k in (4, 8, 12, 16):
            rows += _rows19(self.lk[k], f"stride{k}", k)
        return rows

    def lkfile(self, name="lk.csv", rows=None, trk="lk", **over):
        p = write(self.d / name, self.lk_rows() if rows is None else rows)
        return self.meta(p, trk, **over)

    def paths(self, mode):
        return [self.cand, self.base] if mode != "G-0064" else [self.base]

    def run(self, mode, paths=None, det=0.6):
        return compute(mode, self.paths(mode) if paths is None else paths, det_score=det, videos=self.videos,
                       gt_manifest=self.gt, manifest=self.man, light_manifest=self.lman)


def _hand27(d):
    """The gate statistic written out: 10000 means of 40 draws (seed 20261223), their 2.5th percentile."""
    idx = np.random.default_rng(20261223).integers(0, 40, (10000, 40))
    return float(np.percentile(d[idx].mean(axis=1), 2.5))


def test_d27_constants():
    import sdb.gate_stats as gs
    root = Path(gs.__file__).resolve().parents[1]
    assert gs.SEED_D27 == 20261223 and gs.D27_DET_SCORE == 0.6 and gs.D27_N == 40
    assert gs.D27_GATES == {"G-0062": BAD, "G-0063": gs.BAD_HI, "G-0064": BAD}
    assert gs.D27_VIDEOS == root / "data_manifest/d27_caltech_videos.txt"
    assert gs.D27_GT == root / "data_manifest/d27_caltech_gt.sha256"
    assert gs.D27_MANIFEST == root / "data_manifest/d27_caltech_rtdetr.sha256"
    assert gs.D27_LIGHT_MANIFEST == root / "data_manifest/d27_caltech_light.sha256"
    assert gs.D27_CARRIER == root / "configs/d10_attempt01.json"
    # D24 / D25 untouched
    assert gs.SEED_D24 == 20261209 and gs.SEED_D25 == 20261210
    assert gs.D24_GATES == {"G-0053": BAD, "G-0054": gs.BAD_HI, "G-0055": BAD}
    assert gs.D25_GATES == {"G-0056": BAD, "G-0057": BAD, "G-0058": BAD}


def test_d27_values_equal_hand_computation(tmp_path):
    f = Fx27(tmp_path)
    q = sorted(_SEQS27)
    dh = np.array([sum(f.d10v[s]["HOTA"]) / 12 - sum(f.lk[8][s]["HOTA"]) / 8 for s in q])
    di = np.array([sum(f.d10v[s]["IDSW"]) / 12 - sum(f.lk[8][s]["IDSW"]) / 8 for s in q])
    d8 = np.array([sum(f.lk[8][s]["HOTA"]) / 8 - sum(f.lk[12][s]["HOTA"]) / 12 for s in q])
    assert f.run("G-0062") == [pytest.approx(_hand27(dh), abs=1e-9)]
    assert f.run("G-0063") == [pytest.approx(sum(di) / 40, abs=1e-9)]
    assert f.run("G-0064") == [pytest.approx(_hand27(d8), abs=1e-9)]
    other = np.random.default_rng(20261209).integers(0, 40, (10000, 40))   # D24's seed gives another value
    assert _hand27(dh) != pytest.approx(float(np.percentile(dh[other].mean(1), 2.5)))


def test_d27_constant_difference_is_exact(tmp_path):
    """Every seq's D10 phases = its LK stride8 phases - 0.25: every resample mean is -0.25."""
    f = Fx27(tmp_path)
    f.d10v = {s: {"HOTA": [float(np.mean(f.lk[8][s]["HOTA"])) - 0.25] * 12,
                  "IDSW": [float(np.mean(f.lk[8][s]["IDSW"])) + 2.0] * 12} for s in f.seqs}
    f.cand = f.d10file()
    assert f.run("G-0062") == [pytest.approx(-0.25, abs=1e-9)]
    assert f.run("G-0063") == [pytest.approx(2.0, abs=1e-9)]


@pytest.mark.parametrize("mode,bad", _GATE27)
def test_d27_scores_and_arguments(tmp_path, mode, bad):
    f = Fx27(tmp_path)
    p = f.paths(mode)
    assert f.run(mode) != [bad]
    for det in (None, 0.5, 0.6000001, True, "0.6"):
        assert f.run(mode, det=det) == [bad], det
    assert f.run(mode, paths=p + p[:1]) == [bad] and f.run(mode, paths=[]) == [bad]
    if mode != "G-0064":
        assert f.run(mode, paths=p[::-1]) == [bad] and f.run(mode, paths=p[:1]) == [bad]
    else:
        assert f.run(mode, paths=[f.cand]) == [bad]   # a D10 file as the LK file


@pytest.mark.parametrize("mode,bad", _GATE27)
def test_d27_meta_checks(tmp_path, mode, bad):
    f = Fx27(tmp_path)
    assert f.run(mode) != [bad]
    over_cases = [dict(det_score=0.5), dict(det_score=True), dict(det_score=_DROP27),
                  dict(dets_sha256=_DROP27), dict(dets_sha256=dict(f.rt, **{_SEQS27[1]: "0" * 64})),
                  dict(eval_frames_sha256="0" * 64), dict(eval_frames_sha256=_DROP27),
                  dict(eval_frames_sha256=None),
                  dict(eval_gt_sha256=None), dict(eval_gt_sha256=_DROP27),
                  dict(eval_gt_sha256={q: _hl25.sha256(f"other:{q}".encode()).hexdigest() for q in _SEQS27}),
                  dict(eval_gt_sha256=dict(f.gtsha, **{_SEQS27[7]: "1" * 64})),
                  dict(eval_gt_sha256={q: v for q, v in f.gtsha.items() if q != _SEQS27[0]}),
                  dict(git_commit="beef"), dict(git_commit=_DROP27), dict(tracker="other")]
    for i, over in enumerate(over_cases):
        for which in ((0, 1) if mode != "G-0064" else (0,)):
            q = f.paths(mode)
            if mode != "G-0064" and which == 0:
                q[0] = f.d10file(name=f"m{i}.csv", **over)
            else:
                q[which] = f.lkfile(name=f"m{i}_{which}.csv", **over)
            got = f.run(mode, paths=q)
            if mode == "G-0064" and over in (dict(git_commit="beef"),):
                assert got != [bad]   # one meta: any non-empty commit
            else:
                assert got == [bad], (over, which)
    if mode != "G-0064":
        for over in (dict(light_dets_sha256=dict(f.rt)), dict(light_dets_sha256=_DROP27),
                     dict(carrier_config_sha256="0" * 64), dict(carrier_config_sha256=_DROP27),
                     dict(git_commit=""), dict(git_commit=None)):
            assert f.run(mode, paths=[f.d10file(name="l.csv", **over), f.base]) == [bad], over
        assert f.run(mode, paths=[f.cand, f.lkfile(name="lkl.csv", trk="light")]) == [bad]
        assert f.run(mode, paths=[f.d10file(name="d10lk.csv", trk="lk"), f.base]) == [bad]
    for c in ("", None):
        assert f.run(mode, paths=[f.d10file(name="gc.csv", git_commit=c), f.lkfile(name="gc_lk.csv", git_commit=c)]
                     if mode != "G-0064" else [f.lkfile(name="gc_lk.csv", git_commit=c)]) == [bad], c
    Path(str(f.base) + ".meta.json").unlink()
    assert f.run(mode) == [bad]
    Path(str(f.base) + ".meta.json").write_text("not json")
    assert f.run(mode) == [bad]


@pytest.mark.parametrize("mode,bad", _GATE27)
def test_d27_carrier_config_is_d10_attempt01(tmp_path, monkeypatch, mode, bad):
    import sdb.gate_stats as gs
    f = Fx27(tmp_path)
    assert f.run(mode) != [bad]
    other = tmp_path / "other.json"
    other.write_text('{"light_score": 0.4}\n')
    monkeypatch.setattr(gs, "D27_CARRIER", other)
    got = f.run(mode)
    assert got == [bad] if mode != "G-0064" else got != [bad]
    monkeypatch.setattr(gs, "D27_CARRIER", tmp_path / "absent.json")
    got = f.run(mode)
    assert got == [bad] if mode != "G-0064" else got != [bad]


@pytest.mark.parametrize("mode,bad", _GATE27)
def test_d27_seq_set_and_phases(tmp_path, mode, bad):
    f = Fx27(tmp_path / "a", csv_seqs=_SEQS27[:-1])   # 39 seqs in the CSVs, 40 in the manifests
    assert f.run(mode) == [bad]
    f = Fx27(tmp_path / "b", csv_seqs=_SEQS27[:-1] + ["c99_V999"])
    assert f.run(mode) == [bad]
    f = Fx27(tmp_path / "c", seqs=_SEQS27[:-1])   # a consistent 39-seq world: not 40
    assert f.run(mode) == [bad]
    f = Fx27(tmp_path / "e", seqs=_SEQS27 + ["c99_V999"])   # a consistent 41-seq world
    assert f.run(mode) == [bad]
    f = Fx27(tmp_path / "d")
    if mode != "G-0064":
        miss = f.d10file(name="miss.csv", rows=_rows19(f.d10v, "stride12", 12, drop=(_SEQS27[3], 11)))
        assert f.run(mode, paths=[miss, f.base]) == [bad]
    rows = [r for r in f.lk_rows() if not (r["schedule"] == "stride8" and r["seq"] == _SEQS27[2]
                                            and r["phase"] == 7)]
    assert f.run(mode, paths=[*f.paths(mode)[:-1], f.lkfile(name="lk8miss.csv", rows=rows)]) == [bad]
    if mode == "G-0064":
        rows = [r for r in f.lk_rows() if not (r["schedule"] == "stride12" and r["seq"] == _SEQS27[4]
                                                and r["phase"] == 0)]
        assert f.run(mode, paths=[f.lkfile(name="lk12miss.csv", rows=rows)]) == [bad]


@pytest.mark.parametrize("how", ["absent", "dup", "bad_name_uid", "bad_name_4digits", "bad_name_short", "39", "41",
                                 "blank_only", "csv_style"])
def test_d27_videos_list_problems_are_sentinel(tmp_path, how):
    f = Fx27(tmp_path)
    lines = list(reversed(_SEQS27))
    if how == "absent":
        f.videos.unlink()
    else:
        if how == "dup":
            lines[5] = lines[6]
        elif how == "bad_name_uid":
            lines[5] = "uid_vid_00005"
        elif how == "bad_name_4digits":
            lines[5] = "c00_V0001"
        elif how == "bad_name_short":
            lines[5] = "c00_V01"
        elif how == "39":
            lines = lines[:-1]
        elif how == "41":
            lines.append("c99_V999")
        elif how == "blank_only":
            lines = [""]
        elif how == "csv_style":
            lines[5] = lines[5] + ",1"
        f.videos.write_text("".join(x + "\n" for x in lines))
    for m, b in _GATE27:
        assert f.run(m) == [b], (how, m)


@pytest.mark.parametrize("how", ["absent", "extra_gt_line", "extra_frames_line", "extra_seqinfo_line", "missing_gt",
                                 "no_keyframes", "two_keyframes", "dup_gt", "other_tree", "d24_tree", "junk",
                                 "binary_mode", "dot_path", "keyframes_sha_differs", "gt_sha_differs"])
def test_d27_gt_manifest_problems_are_sentinel(tmp_path, how):
    f = Fx27(tmp_path)
    lines = f.gt_lines()
    if how == "extra_gt_line":   # a 41st gt line, of a seq not in the list
        lines.insert(3, f"{'e' * 64}  data/caltech/c99_V999/gt/gt.txt")
    elif how == "extra_frames_line":
        lines.append(f"{'e' * 64}  data/caltech/{_SEQS27[0]}/img1/00000001.jpg")
    elif how == "extra_seqinfo_line":
        lines.append(f"{'e' * 64}  data/caltech/{_SEQS27[0]}/seqinfo.ini")
    elif how == "missing_gt":
        lines = lines[1:]
    elif how == "no_keyframes":
        lines = lines[:-1]
    elif how == "two_keyframes":
        lines.append(lines[-1])
    elif how == "dup_gt":
        lines.append(lines[0])
    elif how == "other_tree":
        lines = [x.replace("data/caltech/", "data/caltech_kf/") for x in lines]
    elif how == "d24_tree":
        lines = [x.replace("data/caltech/", "data/personpath22/") for x in lines]
    elif how == "junk":
        lines.append("hello")
    elif how == "binary_mode":
        lines[0] = lines[0][:64] + " *" + lines[0][66:]
    elif how == "dot_path":
        lines[0] = lines[0][:66] + "./" + lines[0][66:]
    elif how == "keyframes_sha_differs":   # well-formed, but not what the metas name
        lines[-1] = "1" * 64 + lines[-1][64:]
    elif how == "gt_sha_differs":
        lines[9] = "2" * 64 + lines[9][64:]
    f.write_gt(lines)
    if how == "absent":
        f.gt.unlink()
    for m, b in _GATE27:
        assert f.run(m) == [b], (how, m)


@pytest.mark.parametrize("which", ["rt", "light"])
@pytest.mark.parametrize("how", ["absent", "drop", "extra", "dup", "other_tree", "d24_tree", "sha_differs"])
def test_d27_cache_manifest_problems_are_sentinel(tmp_path, which, how):
    f = Fx27(tmp_path)
    p, sha, kind = (f.man, f.rt, "dets_rtdetr") if which == "rt" else (f.lman, f.light, "dets_light")
    lines = [f"{sha[q]}  runs/{kind}/caltech/{q}.npz" for q in sorted(_SEQS27)]
    if how == "drop":
        lines = lines[1:]
    elif how == "extra":
        lines.append(f"{'f' * 64}  runs/{kind}/caltech/c99_V999.npz")
    elif how == "dup":
        lines.append(lines[0])
    elif how == "other_tree":
        lines[3] = lines[3].replace("/caltech/", "/caltech_check/")
    elif how == "d24_tree":
        lines = [x.replace("/caltech/", "/pp22/") for x in lines]
    elif how == "sha_differs":
        lines[5] = "e" * 64 + lines[5][64:]
    p.write_text("".join(x + "\n" for x in lines))
    if how == "absent":
        p.unlink()
    for m, b in _GATE27:
        got = f.run(m)
        if which == "light" and m == "G-0064":
            assert got != [b], how   # G-0064 reads the LK file only; the light manifest does not enter
        else:
            assert got == [b], (how, m)


def test_d27_cli(tmp_path, monkeypatch, capsys):
    import sdb.gate_stats as gs
    f = Fx27(tmp_path)
    for name, attr in (("videos", "D27_VIDEOS"), ("gt", "D27_GT"), ("man", "D27_MANIFEST"),
                       ("lman", "D27_LIGHT_MANIFEST")):
        monkeypatch.setattr(gs, attr, getattr(f, name))
    for mode, _ in _GATE27:
        p = [str(x) for x in f.paths(mode)]
        assert main([mode, *p, "--det-score", "0.6"]) == 0
        assert capsys.readouterr().out.strip() == repr(f.run(mode)[0])
        for bad_args in (p, [*p, "--det-score", "0.5"], [*p, "--det-score", "0.6", "--light-score", "0.5"]):
            with pytest.raises(SystemExit) as e:
                main([mode, *bad_args])
            assert e.value.code == 2, (mode, bad_args)
    for mode, csvs in (("G-0062", [f.base]), ("G-0063", [f.cand, f.base, f.base]), ("G-0064", [f.cand, f.base])):
        with pytest.raises(SystemExit) as e:
            main([mode, *map(str, csvs), "--det-score", "0.6"])
        assert e.value.code == 2, mode
    capsys.readouterr()
    monkeypatch.setattr(gs, "D27_VIDEOS", tmp_path / "absent")   # default list missing: sentinel
    assert main(["G-0062", str(f.cand), str(f.base), "--det-score", "0.6"]) == 0
    assert capsys.readouterr().out.strip() == repr(-1e9)
    assert main(["G-0063", str(f.cand), str(f.base), "--det-score", "0.6"]) == 0
    assert capsys.readouterr().out.strip() == repr(1e9)


def test_d27_gt_manifest_parser_for_the_script(tmp_path):
    """The parser scripts/d27_caltech.sh calls before any cache: a data prefix (the smoke tree) and n=None."""
    import sdb.gate_stats as gs
    f = Fx27(tmp_path)
    seqs = gs._d27_videos(f.videos)
    assert seqs == sorted(_SEQS27) and gs._d27_videos(f.videos, 40) == seqs and gs._d27_videos(f.videos, 39) is None
    got = gs._d27_gt_manifest(f.gt, seqs)
    assert got == {"keyframes": f.kfsha, "gt": f.gtsha}
    assert gs._d27_gt_manifest(f.gt, seqs, "runs/scratch/cal_smoke") is None
    smoke = tmp_path / "smoke.sha256"
    smoke.write_text(f"{'a' * 64}  runs/scratch/cal_smoke/c01_V000/gt/gt.txt\n{'b' * 64}  runs/scratch/cal_smoke/keyframes.json\n"
                     f"{'c' * 64}  runs/scratch/cal_smoke/c07_V010/gt/gt.txt\n")
    v = tmp_path / "v.txt"
    v.write_text("c07_V010\nc01_V000\n")
    assert gs._d27_videos(v, None) == ["c01_V000", "c07_V010"] and gs._d27_videos(v) is None
    assert gs._d27_gt_manifest(smoke, ["c01_V000", "c07_V010"], "runs/scratch/cal_smoke") == {
        "keyframes": "b" * 64, "gt": {"c01_V000": "a" * 64, "c07_V010": "c" * 64}}
    assert gs._d27_gt_manifest(smoke, ["c01_V000"], "runs/scratch/cal_smoke") is None
