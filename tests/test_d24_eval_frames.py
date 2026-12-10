"""D24 `run_schedules --eval-frames JSON --eval-gt DIR`: the tracker runs on every frame; before TrackEval its
rows are kept on the sequence's key frames only and renumbered 1..K, GT comes from the key-frame tree, seqLength
K. Off (the default), every output is byte-identical to the code before the flag (golden, made at 1aa650c)."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

from sdb.run_schedules import keyframe_rows, main, meta_path

GOLD = Path(__file__).resolve().parent / "golden"
sys.path.insert(0, str(GOLD))
import make_golden_d24  # noqa: E402


# ---- golden: --eval-frames off ----

def test_eval_frames_off_byte_identical_to_golden(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path, n_seq=2, n_frames=40)
    snap = make_golden_d24.snapshot(main, tmp_path, seqs)
    assert snap.pop("csv") == (GOLD / "d24_off.csv").read_text()
    assert snap == json.loads((GOLD / "d24_off.json").read_text())
    meta = json.loads(meta_path(tmp_path / "o.csv").read_text())
    fp = json.loads((tmp_path / "runs.state/fingerprint.json").read_text())
    assert not any(k.startswith("eval_") for k in (*meta, *fp))


# ---- keyframe_rows ----

def test_keyframe_rows_keeps_key_frames_renumbered_in_order():
    text = ("1,1,0.00,0.00,1.00,1.00,0.900,-1,-1,-1\n"
            "1,2,5.00,0.00,1.00,1.00,0.900,-1,-1,-1\n"
            "2,1,0.10,0.00,1.00,1.00,0.900,-1,-1,-1\n"
            "3,1,0.20,0.00,1.00,1.00,0.900,-1,-1,-1\n"
            "5,1,0.40,0.00,1.00,1.00,0.900,-1,-1,-1\n"
            "5,3,9.00,0.00,1.00,1.00,0.900,-1,-1,-1\n"
            "10,1,0.90,0.00,1.00,1.00,0.900,-1,-1,-1\n")
    # key frames 1, 3, 4, 5: frame 4 has no tracker rows; frames 2 and 10 are dropped
    assert keyframe_rows(text, [1, 3, 4, 5]) == (
        "1,1,0.00,0.00,1.00,1.00,0.900,-1,-1,-1\n"
        "1,2,5.00,0.00,1.00,1.00,0.900,-1,-1,-1\n"
        "2,1,0.20,0.00,1.00,1.00,0.900,-1,-1,-1\n"
        "4,1,0.40,0.00,1.00,1.00,0.900,-1,-1,-1\n"
        "4,3,9.00,0.00,1.00,1.00,0.900,-1,-1,-1\n")
    assert keyframe_rows(text, [4]) == ""
    assert keyframe_rows("", [1, 2]) == ""
    assert keyframe_rows(text, [10]) == "1,1,0.90,0.00,1.00,1.00,0.900,-1,-1,-1\n"


# ---- fixtures for --eval-frames on ----

def _kf_tree(tmp_path, seqs, kf, gt_root=None):
    """keyframes.json and the renumbered key-frame GT tree (as sdb.personpath writes them)."""
    gt_root = tmp_path if gt_root is None else gt_root
    (tmp_path / "keyframes.json").write_text(json.dumps(kf, sort_keys=True))
    out = tmp_path / "kfgt"
    for q in seqs:
        new = {f: i + 1 for i, f in enumerate(kf[q])}
        rows = []
        for ln in (gt_root / q / "gt/gt.txt").read_text().splitlines():
            p = ln.split(",")
            if int(p[0]) in new:
                rows.append(",".join([str(new[int(p[0])]), *p[1:]]))
        (out / q / "gt").mkdir(parents=True)
        (out / q / "gt/gt.txt").write_text("".join(r + "\n" for r in rows))
        ini = (tmp_path / q / "seqinfo.ini").read_text().replace("seqLength=40", f"seqLength={len(kf[q])}")
        (out / q / "seqinfo.ini").write_text(ini)
    return tmp_path / "keyframes.json", out


def _args(tmp_path, seqs, out="o.csv", runs="runs", schedules=("every", "stride8"), extra=()):
    return ["--data", str(tmp_path), "--dets", str(tmp_path), "--seqs", *seqs, "--schedules", *schedules,
            "--runs", str(tmp_path / runs), "--out", str(tmp_path / out), "--workers", "2",
            "--det-score", "0.6", *extra]


KF = {"seq01": [1, 3, 4, 10, 20, 21, 33, 40], "seq02": [2, 5, 6, 7, 30]}


def _runs_bytes(runs):
    return {p.relative_to(runs): p.read_bytes() for p in sorted(runs.rglob("*")) if p.is_file()}


def test_eval_frames_all_frames_and_full_gt_equals_off(tmp_path, make_dataset):
    """Key frames = every frame and the full GT tree: the same CSV and run dirs as without the flag."""
    seqs = make_dataset(tmp_path, n_seq=2)
    assert main(_args(tmp_path, seqs, "off.csv", "r_off")) == 0
    (tmp_path / "kf.json").write_text(json.dumps({q: list(range(1, 41)) for q in seqs}))
    assert main(_args(tmp_path, seqs, "on.csv", "r_on",
                      extra=["--eval-frames", str(tmp_path / "kf.json"), "--eval-gt", str(tmp_path)])) == 0
    assert (tmp_path / "on.csv").read_bytes() == (tmp_path / "off.csv").read_bytes()
    assert _runs_bytes(tmp_path / "r_on") == _runs_bytes(tmp_path / "r_off")


def test_eval_frames_on_scores_key_frames_only(tmp_path, make_dataset, monkeypatch):
    import csv
    import sdb.evaluate as ev
    seqs = make_dataset(tmp_path, n_seq=2)
    kfp, kfgt = _kf_tree(tmp_path, seqs, KF)
    assert main(_args(tmp_path, seqs, "off.csv", "r_off")) == 0
    real, seen = ev.evaluate, []

    def spy(gt, trk, lens):
        seen.append((Path(gt), Path(trk).name, dict(lens),
                     {q: (Path(trk) / f"{q}.txt").read_text() for q in seqs}))
        return real(gt, trk, lens)
    monkeypatch.setattr(ev, "evaluate", spy)
    assert main(_args(tmp_path, seqs, "on.csv", "r_on",
                      extra=["--eval-frames", str(kfp), "--eval-gt", str(kfgt)])) == 0
    # the tracker ran on every frame: run dirs as without the flag
    assert _runs_bytes(tmp_path / "r_on") == _runs_bytes(tmp_path / "r_off")
    assert len(seen) == 9
    names = ["every"] + [f"stride8_p{k}" for k in range(8)]   # evaluation order
    for (gt, tmpname, lens, files), name in zip(seen, names):
        assert gt == kfgt and lens == {q: len(KF[q]) for q in seqs}
        assert tmpname.startswith(f"kf_{name}_") and not (tmp_path / "r_on" / tmpname).exists()
        for q in seqs:
            full = (tmp_path / "r_on" / name / f"{q}.txt").read_text()
            assert files[q] == keyframe_rows(full, KF[q])
            assert {int(x.split(",")[0]) for x in files[q].splitlines()} <= set(range(1, len(KF[q]) + 1))
    off = list(csv.DictReader(open(tmp_path / "off.csv")))
    on = list(csv.DictReader(open(tmp_path / "on.csv")))
    assert [list(r) for r in on] == [list(r) for r in off]   # same columns
    assert [(r["schedule"], r["phase"], r["seq"], r["calls"], r["frames"]) for r in on] == \
        [(r["schedule"], r["phase"], r["seq"], r["calls"], r["frames"]) for r in off]
    assert all(r["frames"] == "40" for r in on)   # frames = N, calls over N
    assert [r["HOTA"] for r in on] != [r["HOTA"] for r in off]
    # the CSV metric is the TrackEval value on the filtered, renumbered files
    trk = tmp_path / "manual"
    trk.mkdir()
    for q in seqs:
        (trk / f"{q}.txt").write_text(keyframe_rows((tmp_path / "r_on/stride8_p3" / f"{q}.txt").read_text(), KF[q]))
    want = real(kfgt, trk, {q: len(KF[q]) for q in seqs})
    for r in on:
        if r["schedule"] == "stride8" and r["phase"] == "3":
            assert float(r["HOTA"]) == want[r["seq"]]["HOTA"] and int(r["IDSW"]) == want[r["seq"]]["IDSW"]


def test_eval_frames_meta_and_fingerprint(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path, n_seq=1)
    kfp, kfgt = _kf_tree(tmp_path, seqs, {"seq01": KF["seq01"]})
    ex = ["--eval-frames", str(kfp), "--eval-gt", str(kfgt)]
    assert main(_args(tmp_path, seqs, schedules=("every",), extra=ex)) == 0
    sha = hashlib.sha256(kfp.read_bytes()).hexdigest()
    meta = json.loads(meta_path(tmp_path / "o.csv").read_text())
    assert meta["eval_frames_sha256"] == sha
    assert meta["eval_gt_sha256"] == {"seq01": hashlib.sha256((kfgt / "seq01/gt/gt.txt").read_bytes()).hexdigest()}
    fp = json.loads((tmp_path / "runs.state/fingerprint.json").read_text())
    assert fp["eval_frames_sha256"] == sha and fp["eval_gt"] == str(kfgt)
    assert set(fp["eval_gt_sha256"]["seq01"]) == {"gt/gt.txt", "seqinfo.ini"}
    ref = (tmp_path / "o.csv").read_bytes()
    assert main(_args(tmp_path, seqs, "r.csv", schedules=("every",), extra=ex + ["--resume"])) == 0
    assert (tmp_path / "r.csv").read_bytes() == ref
    with pytest.raises(SystemExit) as e:   # resume without the flag: fingerprint differs
        main(_args(tmp_path, seqs, "x.csv", schedules=("every",), extra=["--resume"]))
    assert e.value.code == 2
    kfp.write_text(json.dumps({"seq01": KF["seq01"][:-1]}))   # another key-frame list
    (kfgt / "seq01/seqinfo.ini").write_text((kfgt / "seq01/seqinfo.ini").read_text().replace(
        f"seqLength={len(KF['seq01'])}", f"seqLength={len(KF['seq01']) - 1}"))
    with pytest.raises(SystemExit) as e:
        main(_args(tmp_path, seqs, "x.csv", schedules=("every",), extra=ex + ["--resume"]))
    assert e.value.code == 2


def test_eval_gt_change_refuses_resume(tmp_path, make_dataset):
    seqs = make_dataset(tmp_path, n_seq=1)
    kfp, kfgt = _kf_tree(tmp_path, seqs, {"seq01": KF["seq01"]})
    ex = ["--eval-frames", str(kfp), "--eval-gt", str(kfgt)]
    assert main(_args(tmp_path, seqs, schedules=("every",), extra=ex)) == 0
    with open(kfgt / "seq01/gt/gt.txt", "a") as fh:
        fh.write("1,9,1,1,2,2,1,1,1\n")
    with pytest.raises(SystemExit) as e:
        main(_args(tmp_path, seqs, "x.csv", schedules=("every",), extra=ex + ["--resume"]))
    assert e.value.code == 2


def test_eval_frames_key_frame_without_tracker_rows(tmp_path, make_dataset):
    """Detections removed from frame 25 on (every schedule): no tracker rows there; key frames 30 and 40 keep
    their GT and are scored as misses."""
    import numpy as np
    seqs = make_dataset(tmp_path, n_seq=1)
    d = dict(np.load(tmp_path / "seq01.npz"))
    keep = d["frame"] < 25
    np.savez(tmp_path / "seq01.npz", **{**d, "boxes": d["boxes"][keep], "scores": d["scores"][keep],
                                        "frame": d["frame"][keep]})
    kf = {"seq01": [1, 10, 30, 40]}
    kfp, kfgt = _kf_tree(tmp_path, seqs, kf)
    assert main(_args(tmp_path, seqs, schedules=("every",),
                      extra=["--eval-frames", str(kfp), "--eval-gt", str(kfgt)])) == 0
    full = (tmp_path / "runs/every/seq01.txt").read_text()
    assert not any(int(x.split(",")[0]) in (30, 40) for x in full.splitlines())
    assert {int(x.split(",")[0]) for x in keyframe_rows(full, kf["seq01"]).splitlines()} == {1, 2}
    import csv
    (row,) = list(csv.DictReader(open(tmp_path / "o.csv")))
    assert row["frames"] == "40" and 0 < float(row["HOTA"]) < 100


# ---- validation: before any job, stale outputs kept ----

def _bad(tmp_path, seqs, extra, capsys, msg):
    out = tmp_path / "o.csv"
    out.write_text("stale")
    with pytest.raises(SystemExit) as e:
        main(_args(tmp_path, seqs, extra=extra))
    assert e.value.code == 2 and out.read_text() == "stale"
    assert not (tmp_path / "runs").exists()
    assert msg in capsys.readouterr().err


@pytest.mark.parametrize("lst", [[], [0, 3], [3, 2], [2, 2], [1, 41], ["1"], [1.0], [True], None, {"1": 1}])
def test_eval_frames_bad_lists_rejected(tmp_path, make_dataset, capsys, lst):
    seqs = make_dataset(tmp_path, n_seq=2)
    kfp, kfgt = _kf_tree(tmp_path, seqs, KF)
    kfp.write_text(json.dumps({"seq01": lst, "seq02": KF["seq02"]}))
    _bad(tmp_path, seqs, ["--eval-frames", str(kfp), "--eval-gt", str(kfgt)], capsys, "--eval-frames")


def test_eval_frames_argument_errors(tmp_path, make_dataset, capsys):
    seqs = make_dataset(tmp_path, n_seq=2)
    kfp, kfgt = _kf_tree(tmp_path, seqs, KF)
    _bad(tmp_path, seqs, ["--eval-frames", str(kfp)], capsys, "--eval-gt")
    _bad(tmp_path, seqs, ["--eval-gt", str(kfgt)], capsys, "--eval-frames")
    kfp.write_text(json.dumps({"seq01": KF["seq01"]}))   # no seq02
    _bad(tmp_path, seqs, ["--eval-frames", str(kfp), "--eval-gt", str(kfgt)], capsys, "seq02")
    kfp.write_text("[1, 2]")
    _bad(tmp_path, seqs, ["--eval-frames", str(kfp), "--eval-gt", str(kfgt)], capsys, "--eval-frames")
    kfp.write_text("not json")
    _bad(tmp_path, seqs, ["--eval-frames", str(kfp), "--eval-gt", str(kfgt)], capsys, "--eval-frames")
    _bad(tmp_path, seqs, ["--eval-frames", str(tmp_path / "none.json"), "--eval-gt", str(kfgt)], capsys,
         "--eval-frames")


def test_eval_gt_tree_checked(tmp_path, make_dataset, capsys):
    seqs = make_dataset(tmp_path, n_seq=2)
    kfp, kfgt = _kf_tree(tmp_path, seqs, KF)
    ini = kfgt / "seq02/seqinfo.ini"
    good = ini.read_text()
    ini.write_text(good.replace("seqLength=5", "seqLength=6"))   # seqLength must be K
    _bad(tmp_path, seqs, ["--eval-frames", str(kfp), "--eval-gt", str(kfgt)], capsys, "seqLength")
    ini.unlink()
    _bad(tmp_path, seqs, ["--eval-frames", str(kfp), "--eval-gt", str(kfgt)], capsys, "seqinfo.ini")
    ini.write_text(good)
    (kfgt / "seq01/gt/gt.txt").unlink()
    _bad(tmp_path, seqs, ["--eval-frames", str(kfp), "--eval-gt", str(kfgt)], capsys, "gt.txt")
    shutil.rmtree(kfgt)
    _bad(tmp_path, seqs, ["--eval-frames", str(kfp), "--eval-gt", str(kfgt)], capsys, "gt.txt")


def test_eval_gt_seqinfo_undecodable_is_argument_error(tmp_path, make_dataset, capsys):
    seqs = make_dataset(tmp_path, n_seq=2)
    kfp, kfgt = _kf_tree(tmp_path, seqs, KF)
    (kfgt / "seq02/seqinfo.ini").write_bytes(b"[Sequence]\nseqLength=5\n\xff\xfe\x80\n")
    _bad(tmp_path, seqs, ["--eval-frames", str(kfp), "--eval-gt", str(kfgt)], capsys, "seqinfo.ini")
