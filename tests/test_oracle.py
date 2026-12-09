import csv
import itertools
import json

import numpy as np
import pytest

from sdb.oracle import (call_cap, carry_table, check_schedule, dp_schedule, errors_from_rows,
                        main, total_error)


def test_call_cap():
    assert call_cap(403, 12) == 34
    assert call_cap(13, 12) == 2
    assert call_cap(12, 12) == 1


def _valid(calls, n, n_max, gmax):
    return (calls[0] == 1 and len(calls) <= n_max and calls == sorted(set(calls))
            and all(b - a <= gmax for a, b in zip(calls, calls[1:] + [n + 1])))


def test_dp_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(30):
        n = int(rng.integers(5, 15))
        G = 6
        T = rng.random((n, G))
        for a in range(1, n + 1):  # NaN where a + d > n, as carry_table
            T[a - 1, n + 1 - a:] = np.nan
        for n_max in (1, 2, 3):
            for gmax in (4, 6):
                best = None
                for m in range(1, n_max + 1):
                    for rest in itertools.combinations(range(2, n + 1), m - 1):
                        c = [1, *rest]
                        if _valid(c, n, n_max, gmax):
                            e = total_error(T, c)
                            best = e if best is None else min(best, e)
                if n_max * gmax < n:
                    assert best is None
                    with pytest.raises(ValueError):
                        dp_schedule(T, n_max, gmax)
                    continue
                calls = dp_schedule(T, n_max, gmax)
                assert _valid(calls, n, n_max, gmax)
                assert abs(total_error(T, calls) - best) <= 1e-12


def test_dp_gmax_above_table_width_rejected():
    with pytest.raises(ValueError):
        dp_schedule(np.zeros((10, 4)), 5, 5)


def test_dp_fewer_calls():
    n = 8
    T = np.ones((n, n))
    T[0, :] = 0.0
    assert dp_schedule(T, 3, n) == [1]


def test_dp_tie_earliest():
    # n = 10, n_max = 3, gmax = 4, every entry 1: every feasible schedule costs 10, so the
    # fewest calls win: 2 calls cover at most 8 frames, so 3 calls. Backtracking from c = 11,
    # j = 3: a in [7, 10]; V[2][a] is finite for a - 1 <= 8, all tie, first argmin a = 7.
    # Then c = 7, j = 2: a in [3, 6]; V[1][a] is finite for a - 1 <= 4, first argmin a = 3.
    n = 10
    T = np.ones((n, n))
    assert dp_schedule(T, 3, 4) == [1, 3, 7]


def test_check_schedule_flags_each_violation():
    assert check_schedule([1, 5, 9], 10, 3, 4) == []
    assert check_schedule([2, 5, 9], 10, 3, 4)          # frame 1 missing
    assert check_schedule([1, 3, 5, 9], 10, 3, 4)       # cap
    assert check_schedule([1, 6, 9], 10, 3, 4)          # gap 5
    assert check_schedule([1, 5], 10, 3, 4)             # tail gap 6


def _tamper(tmp_path, seq):
    """Frames 7 and 8 without detections, one frame-10 detection below DET_SCORE, frame 13
    without GT."""
    p = tmp_path / f"{seq}.npz"
    z = dict(np.load(p))
    keep = ~np.isin(z["frame"], [7, 8])
    for k in ("boxes", "scores", "frame"):
        z[k] = z[k][keep]
    z["scores"][np.flatnonzero(z["frame"] == 10)[0]] = 0.3
    np.savez(p, **z)
    g = tmp_path / seq / "gt" / "gt.txt"
    g.write_text("".join(l + "\n" for l in g.read_text().splitlines()
                         if not l.startswith("13,")))


def test_table_matches_tracker(tmp_path, make_dataset):
    from sdb.policy import load_gt
    from sdb.track import run_sequence, stride_schedule
    seq = make_dataset(tmp_path, n_seq=1)[0]
    _tamper(tmp_path, seq)
    files = sorted((tmp_path / seq / "img1").glob("*.jpg"))
    dets = dict(np.load(tmp_path / f"{seq}.npz"))
    gt = load_gt(tmp_path / seq)
    assert 13 not in gt
    n = len(files)
    T = carry_table(files, dets, gt, G=6)
    assert T.shape == (n, 6) and T.dtype == np.float64
    assert np.isnan(T[n - 1, 1:]).all() and not np.isnan(T[n - 6]).any()
    for p in (0, 1):
        rows, _ = run_sequence(files, dets, stride_schedule(3, p))
        err = errors_from_rows(rows, gt, n)
        calls = [1] + [t for t in range(2, n + 1) if (t - 1) % 3 == p]
        want = np.empty(n)
        for t in range(1, n + 1):
            a = max(c for c in calls if c <= t)
            want[t - 1] = T[a - 1, t - a]
        assert np.abs(err - want).max() <= 1e-6
        assert abs(total_error(T, calls) - want.sum()) <= 1e-9
    assert (T[6, :] == 1.0).all()            # frame 7: GT, no detections
    assert T[12 - 1, 1] == 0.0               # frame 13 (no GT) from frame 12


def test_cli_writes_and_asserts(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path)
    out = tmp_path / "oracle"
    rc = main(["--data", str(tmp_path), "--dets", str(tmp_path), "--seqs", *seqs,
               "--out-dir", str(out), "--gmax", "12", "--budgets", "2", "3", "--workers", "2"])
    assert rc == 0
    for q in seqs:
        T = np.load(out / f"{q}.table.npy")
        assert T.shape == (40, 12)
    sch = json.loads((out / "schedules.json").read_text())
    assert sorted(sch) == ["2", "3"] and sorted(sch["2"]) == seqs
    assert (out / "schedules.json").read_text() == json.dumps(sch, sort_keys=True)
    rows = list(csv.DictReader(open(out / "summary.csv", newline="")))
    assert len(rows) == 4
    assert list(rows[0]) == ["seq", "k", "n", "n_max", "calls", "oracle_err", "stride_p0_err"]
    assert [(r["seq"], r["k"]) for r in rows] == [(q, k) for q in seqs for k in ("2", "3")]
    for r in rows:
        assert float(r["oracle_err"]) <= float(r["stride_p0_err"])
        assert int(r["calls"]) == len(sch[r["k"]][r["seq"]]) <= int(r["n_max"])
        assert int(r["n_max"]) == call_cap(40, int(r["k"]))


def test_cli_gmax_must_cover_largest_budget(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path, n_seq=1)
    out = tmp_path / "oracle"
    with pytest.raises(SystemExit) as e:
        main(["--data", str(tmp_path), "--dets", str(tmp_path), "--seqs", *seqs,
              "--out-dir", str(out), "--gmax", "8", "--budgets", "2", "3"])
    assert e.value.code != 0
    assert not out.exists()


def _inline_pool(monkeypatch):
    """Run the CLI's worker jobs in-process so monkeypatched constants reach them."""
    import sdb.oracle as o

    class _Pool:
        def __init__(self, n): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def imap_unordered(self, f, jobs, chunksize=1): return map(f, jobs)

    class _Ctx:
        Pool = _Pool

    monkeypatch.setattr(o.mp, "get_context", lambda m: _Ctx)


def test_cli_failed_check_exits_1_and_writes_nothing(tmp_path, make_dataset, monkeypatch, capsys):
    import sdb.oracle as o
    _inline_pool(monkeypatch)
    monkeypatch.setattr(o, "CHECK1_TOL", -1.0)
    seqs = make_dataset(tmp_path, n_seq=1)
    out = tmp_path / "oracle"
    rc = main(["--data", str(tmp_path), "--dets", str(tmp_path), "--seqs", *seqs,
               "--out-dir", str(out), "--gmax", "12", "--budgets", "2", "3", "--workers", "1"])
    assert rc == 1
    assert "ORACLE CHECK FAILED" in capsys.readouterr().err
    assert not out.exists()


def test_cli_refuses_nonempty_out_dir(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path, n_seq=1)
    out = tmp_path / "oracle"
    out.mkdir()
    (out / "stale.txt").write_text("x")
    with pytest.raises(SystemExit) as e:
        main(["--data", str(tmp_path), "--dets", str(tmp_path), "--seqs", *seqs,
              "--out-dir", str(out), "--gmax", "12", "--budgets", "2", "3"])
    assert e.value.code == 2
    assert [p.name for p in out.iterdir()] == ["stale.txt"]


def test_cli_meta_json_identical_across_passes(tmp_path, make_dataset):
    import hashlib
    seqs = make_dataset(tmp_path, n_seq=2)
    outs = []
    for name in ("A", "B"):
        out = tmp_path / "x" / name / "oracle"      # existing but empty dir is accepted
        out.mkdir(parents=True)
        argv = ["--data", str(tmp_path), "--dets", str(tmp_path), "--seqs", *seqs,
                "--out-dir", str(out), "--gmax", "12", "--budgets", "2", "3", "--workers", "2"]
        assert main(argv) == 0
        outs.append(out)
    a, b = (o / "meta.json" for o in outs)
    assert a.read_bytes() == b.read_bytes()
    m = json.loads(a.read_text())
    assert a.read_text() == json.dumps(m, sort_keys=True)
    assert sorted(m) == ["argv", "budgets", "dets_sha256", "git_commit", "gmax", "gt_sha256", "seqs"]
    assert m["gmax"] == 12 and m["budgets"] == [2, 3] and m["seqs"] == seqs
    assert "--out-dir" not in m["argv"] and not any("oracle" in x for x in m["argv"])
    assert m["dets_sha256"] == {q: hashlib.sha256((tmp_path / f"{q}.npz").read_bytes()).hexdigest()
                                for q in seqs}
    assert m["gt_sha256"] == {q: hashlib.sha256((tmp_path / q / "gt" / "gt.txt").read_bytes()).hexdigest()
                              for q in seqs}
    assert isinstance(m["git_commit"], str) and len(m["git_commit"]) == 40
    assert (diff := __import__("filecmp").dircmp(*outs)).diff_files == [] and diff.left_only == []
