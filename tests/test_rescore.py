"""D25 `sdb.rescore`: the tracker files of a run_schedules --eval-frames run scored again on the key frames against
another GT tree, without re-running the tracker. Against the run's own GT tree the metric columns are the source's,
byte for byte."""
import csv
import hashlib
import json
import shutil

import pytest

from sdb.rescore import main as rescore
from sdb.run_schedules import FIELDS, main as run, meta_path
from test_d24_eval_frames import KF, _args, _kf_tree

METRICS = ["HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW"]
COPIED = [f for f in FIELDS if f not in METRICS]


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _rows(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


@pytest.fixture
def source(tmp_path, make_dataset):
    """A small key-frame run (every + stride8, two sequences) and its CSV, meta and GT trees."""
    seqs = make_dataset(tmp_path, n_seq=2)
    kfp, kfgt = _kf_tree(tmp_path, seqs, KF)
    assert run(_args(tmp_path, seqs, "src.csv", "runs",
                     extra=["--eval-frames", str(kfp), "--eval-gt", str(kfgt)])) == 0
    # a second GT tree: seq01 loses track 2 and track 3 is shifted; seq02 unchanged
    other = tmp_path / "kfgt_other"
    shutil.copytree(kfgt, other)
    g = other / "seq01/gt/gt.txt"
    lines = []
    for ln in g.read_text().splitlines():
        p = ln.split(",")
        if p[1] == "2":
            continue
        if p[1] == "3":
            p[2] = f"{float(p[2]) + 6:.2f}"
        lines.append(",".join(p))
    g.write_text("".join(x + "\n" for x in lines))
    return {"tmp": tmp_path, "seqs": seqs, "kfp": kfp, "kfgt": kfgt, "other": other,
            "src": tmp_path / "src.csv", "runs": tmp_path / "runs"}


def _rs(s, gt, out="out.csv", runs=None, src=None, kfp=None):
    return ["--src", str(src or s["src"]), "--runs", str(runs or s["runs"]),
            "--eval-frames", str(kfp or s["kfp"]), "--eval-gt", str(gt), "--out", str(s["tmp"] / out)]


def test_rescore_against_same_gt_reproduces_source(source):
    s = source
    assert rescore(_rs(s, s["kfgt"])) == 0
    # every column, metric columns included, byte-identical: the CSV is the source's bytes
    assert (s["tmp"] / "out.csv").read_bytes() == s["src"].read_bytes()


def test_rescore_other_gt_changes_metrics_only(source):
    s = source
    assert rescore(_rs(s, s["other"])) == 0
    src, out = _rows(s["src"]), _rows(s["tmp"] / "out.csv")
    with open(s["tmp"] / "out.csv", newline="") as fh:
        assert next(csv.reader(fh)) == FIELDS
    assert len(out) == len(src) == 9 * 2
    for a, b in zip(src, out):
        assert {k: a[k] for k in COPIED} == {k: b[k] for k in COPIED}
        if b["seq"] == "seq02":   # its GT did not change
            assert {k: a[k] for k in METRICS} == {k: b[k] for k in METRICS}
        else:
            assert float(b["HOTA"]) != float(a["HOTA"])
    # the run dir is untouched and no temporary file is left in it
    assert sorted(p.name for p in s["runs"].iterdir()) == ["every"] + [f"stride8_p{k}" for k in range(8)]
    assert all(sorted(p.name for p in d.iterdir()) == ["seq01.txt", "seq02.txt"] for d in s["runs"].iterdir())


def test_missing_tracker_file_refuses(source, capsys):
    s = source
    (s["runs"] / "stride8_p3/seq02.txt").unlink()
    out = s["tmp"] / "out.csv"
    assert rescore(_rs(s, s["other"])) == 2
    assert "stride8_p3/seq02.txt" in capsys.readouterr().err
    assert not out.exists() and not meta_path(out).exists()


def test_eval_frames_mismatch_refuses(source, capsys):
    s = source
    kf2 = s["tmp"] / "kf2.json"
    kf2.write_text(json.dumps(KF, sort_keys=True, indent=1))   # same lists, other bytes
    out = s["tmp"] / "out.csv"
    assert rescore(_rs(s, s["kfgt"], kfp=kf2)) == 2
    assert "eval_frames_sha256" in capsys.readouterr().err
    assert not out.exists() and not meta_path(out).exists()


def test_refusal_touches_no_output(source):
    """As run_schedules: an earlier --out and its meta are removed only once the inputs are valid; a refusal
    writes and removes nothing."""
    s = source
    out = s["tmp"] / "out.csv"
    assert rescore(_rs(s, s["other"])) == 0
    before = (out.read_bytes(), meta_path(out).read_bytes())
    (s["runs"] / "every/seq01.txt").unlink()
    assert rescore(_rs(s, s["kfgt"])) == 2
    assert (out.read_bytes(), meta_path(out).read_bytes()) == before
    assert not list(s["tmp"].glob("out*.tmp"))


def test_meta_fields(source):
    s = source
    assert rescore(_rs(s, s["other"])) == 0
    src_meta = json.loads(meta_path(s["src"]).read_text())
    meta = json.loads(meta_path(s["tmp"] / "out.csv").read_text())
    assert set(meta) == set(src_meta) | {"rescored_from", "tracker_files_sha256", "rescore_argv",
                                         "rescore_git_commit"}
    assert meta["rescore_argv"] == ["rescore", *_rs(s, s["other"])]
    import subprocess
    assert meta["rescore_git_commit"] == subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                                        text=True, check=True).stdout.strip()
    for k in src_meta:
        if k != "eval_gt_sha256":
            assert meta[k] == src_meta[k], k
    assert meta["eval_gt_sha256"] == {q: _sha(s["other"] / q / "gt/gt.txt") for q in s["seqs"]}
    assert meta["eval_gt_sha256"] != src_meta["eval_gt_sha256"]
    assert meta["rescored_from"] == _sha(s["src"])
    names = ["every"] + [f"stride8_p{k}" for k in range(8)]
    assert meta["tracker_files_sha256"] == {f"{d}/{q}": _sha(s["runs"] / d / f"{q}.txt")
                                            for d in names for q in s["seqs"]}


def test_source_without_eval_frames_refuses(tmp_path, make_dataset, capsys):
    """A source CSV that was not scored on key frames has no eval_frames_sha256: refused."""
    seqs = make_dataset(tmp_path, n_seq=1)
    kfp, kfgt = _kf_tree(tmp_path, seqs, {"seq01": KF["seq01"]})
    assert run(_args(tmp_path, seqs, "src.csv", "runs", schedules=("every",))) == 0
    s = {"tmp": tmp_path, "src": tmp_path / "src.csv", "runs": tmp_path / "runs", "kfp": kfp}
    assert rescore(_rs(s, kfgt)) == 2
    assert "eval_frames_sha256" in capsys.readouterr().err
    assert not (tmp_path / "out.csv").exists()
