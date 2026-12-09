import csv

import numpy as np
import pytest

from sdb.oracle_report import decision, main, paired_ci, table

HEAD = ["schedule", "phase", "seq", "calls", "frames", "HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW",
        "config_sha256"]


def _write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(HEAD)
        for sch, ph, seq, calls, hota, deta, assa, idsw in rows:
            w.writerow([sch, ph, seq, calls, 100, hota, deta, assa, 0.0, 0.0, idsw, ""])


def _fixture(tmp_path, seqs=("s1", "s2"), phases=None):
    stride, oracle, summ = [], [], []
    for k in (8, 12, 16):
        for i, q in enumerate(seqs):
            for p in (range(k) if phases is None else phases(k)):
                # HOTA of phase p: 50 + i*10 + (p % 2) -> mean over k even phases = 50 + 10 i + 0.5
                stride.append((f"stride{k}", p, q, 10 + k, 50.0 + 10 * i + (p % 2), 40.0 + i, 30.0 + i,
                               4 + p))
            oracle.append((f"oracle{k}", -1, q, 9 + k, 60.0 + 10 * i + k / 100, 45.0 + i, 35.0 + i, 3))
            summ.append({"seq": q, "k": k, "n": 100, "n_max": 13, "calls": 9 + k, "oracle_err": 2.0 + i,
                         "stride_p0_err": 4.0 + 2 * i})
    _write(tmp_path / "s.csv", stride)
    _write(tmp_path / "o.csv", oracle)
    with open(tmp_path / "m.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(summ)
    return tmp_path / "s.csv", tmp_path / "o.csv", tmp_path / "m.csv"


def test_paired_ci_matches_numpy():
    d = np.arange(20.0)
    rng = np.random.default_rng(20261207)
    idx = rng.integers(0, 20, (10000, 20))
    m = d[idx].mean(axis=1)
    want = (float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))
    assert paired_ci(d) == pytest.approx(want, abs=0, rel=0)


def test_table_hand_computed(tmp_path):
    rows = table(*_fixture(tmp_path))
    assert [r["k"] for r in rows] == [8, 12, 16]
    r = rows[0]
    # stride mean per seq: s1 50.5, s2 60.5 ; best phase: 51, 61 ; oracle 60.08, 70.08
    assert r["n_seq"] == 2
    assert r["stride_hota"] == pytest.approx(55.5)
    assert r["best_phase_hota"] == pytest.approx(56.0)
    assert r["oracle_hota"] == pytest.approx(65.08)
    assert r["gain"] == pytest.approx(9.58)          # both sequences gain 9.58
    assert r["gain_lo"] == pytest.approx(9.58) and r["gain_hi"] == pytest.approx(9.58)
    assert r["best_gain"] == pytest.approx(9.08)
    assert r["stride_calls"] == pytest.approx(18) and r["oracle_calls"] == pytest.approx(17)
    assert r["stride_deta"] == pytest.approx(40.5) and r["oracle_deta"] == pytest.approx(45.5)
    assert r["stride_assa"] == pytest.approx(30.5) and r["oracle_assa"] == pytest.approx(35.5)
    assert r["stride_idsw"] == pytest.approx(4 + 3.5) and r["oracle_idsw"] == pytest.approx(3)
    assert r["stride_p0_err"] == pytest.approx(5.0) and r["oracle_err"] == pytest.approx(2.5)
    assert set(r) == {"k", "n_seq", "stride_hota", "best_phase_hota", "oracle_hota", "gain", "gain_lo",
                      "gain_hi", "best_gain", "best_lo", "best_hi", "stride_calls", "oracle_calls",
                      "stride_deta", "oracle_deta", "stride_assa", "oracle_assa", "stride_idsw",
                      "oracle_idsw", "stride_p0_err", "oracle_err"}


def test_table_summary_calls_must_match_oracle_csv(tmp_path):
    s, o, m = _fixture(tmp_path)
    rows = list(csv.DictReader(open(m, newline="")))
    rows[0]["calls"] = 10     # oracle CSV has 9 + k
    with open(m, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(ValueError, match="calls"):
        table(s, o, m)


def test_table_oracle_calls_above_a_stride_phase(tmp_path):
    s, o, m = _fixture(tmp_path)
    # oracle calls 9 + k, stride calls 10 + k: raise oracle above stride in both CSV and summary
    rows = list(csv.DictReader(open(o, newline="")))
    for r in rows:
        if r["schedule"] == "oracle8" and r["seq"] == "s1":
            r["calls"] = 99
    with open(o, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    srows = list(csv.DictReader(open(m, newline="")))
    for r in srows:
        r["calls"] = 99 if (r["k"], r["seq"]) == ("8", "s1") else int(r["calls"])
    # keep other summary calls consistent with the oracle CSV (9 + k)
    for r in srows:
        if (r["k"], r["seq"]) != ("8", "s1"):
            r["calls"] = 9 + int(r["k"])
    with open(m, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(srows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(srows)
    with pytest.raises(ValueError, match="stride phase"):
        table(s, o, m)


def test_table_wrong_phase_count(tmp_path):
    with pytest.raises(ValueError, match="phase"):
        table(*_fixture(tmp_path, phases=lambda k: range(k - 1)))


def test_table_wrong_sequence_set(tmp_path):
    s, o, m = _fixture(tmp_path)
    _write(o, [("oracle8", -1, "zz", 9, 1.0, 1.0, 1.0, 1)])
    with pytest.raises(ValueError, match="sequence"):
        table(s, o, m)


@pytest.mark.parametrize("lo,hi,want", [(1.0, 2.0, "reopen"), (-1.0, 0.99, "close"),
                                        (0.5, 1.5, "inconclusive")])
def test_decision(lo, hi, want):
    assert decision({"gain_lo": lo, "gain_hi": hi}) == want


def test_cli(tmp_path, capsys):
    s, o, m = _fixture(tmp_path)
    out = tmp_path / "t.csv"
    assert main([str(s), str(o), str(m), "--out", str(out)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[-1].startswith("decision@1in12: reopen gain=") and "CI=[" in lines[-1]
    rows = list(csv.DictReader(open(out, newline="")))
    assert [r["k"] for r in rows] == ["8", "12", "16"]
    assert float(rows[0]["gain"]) == pytest.approx(9.58)
