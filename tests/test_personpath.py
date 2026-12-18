"""Tests for sdb.personpath (D24 PersonPath22 preparation) on synthetic zips only."""
import hashlib
import json
import random
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from sdb import personpath as pp

W, H = 32, 24


def _entity(fidx, eid, labels, bb=(2.0, 3.0, 5.0, 6.0), fps=25.0):
    return {"bb": list(bb), "blob": {"frame_idx": fidx}, "id": eid,
            "labels": {k: 1 for k in labels}, "confidence": 1.0,
            "time": fidx / fps * 1000.0}


def _anno(uid, n_frames, fps=25.0, entities=None):
    if entities is None:
        entities = [_entity(0, 0, ["person"], fps=fps), _entity(0, 1, ["crowd"], fps=fps),
                    _entity(2, 0, ["person", "reflection"], fps=fps)]
    return {"entities": entities,
            "metadata": {"data_path": f"{uid}.mp4", "fps": fps,
                         "number_of_frames": float(n_frames),
                         "resolution": {"height": H, "width": W},
                         "duration": n_frames / fps}}


def _mp4(path, n, seed=0):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))
    rng = np.random.default_rng(seed)
    for i in range(n):
        w.write(rng.integers(0, 255, (H, W, 3), dtype=np.uint8))
    w.release()


def _zips(root, videos):
    """videos: {uid: (anno dict or None, real frame count or None)}."""
    az, vz = root / "anno_amodal.zip", root / "videos.zip"
    with zipfile.ZipFile(az, "w") as z:
        z.writestr("anno_amodal_2022.json", "{}")
        z.writestr("anno_amodal_2022/", "")
        for uid, (anno, _) in videos.items():
            if anno is not None:
                z.writestr(f"anno_amodal_2022/{uid}.mp4.json", json.dumps(anno))
    with zipfile.ZipFile(vz, "w") as z:
        for i, (uid, (_, n)) in enumerate(videos.items()):
            if n is not None:
                p = root / f"{uid}.mp4"
                _mp4(p, n, seed=i)
                z.write(p, f"dataset/raw_data/{uid}.mp4")
                p.unlink()
    return az, vz


# ---------------------------------------------------------------- class / GT

@pytest.mark.parametrize("labels,cls", [
    (["person", "reflection"], 12), (["crowd", "reflection"], 12),
    (["person", "crowd"], 8), (["crowd", "person_in_vehicle"], 8),
    (["person_in_vehicle", "fully_occluded"], 2), (["person_on_open_vehicle"], 2),
    (["sitting_person", "person"], 1), (["standing_person"], 1),
    (["severly_occluded_person", "person_in_background"], 1),
])
def test_class_precedence(labels, cls):
    assert pp.entity_class({k: 1 for k in labels}) == cls


def test_unknown_label_raises():
    with pytest.raises(pp.UnknownLabel):
        pp.entity_class({"person": 1, "dog": 1})
    with pytest.raises(pp.UnknownLabel):
        pp.convert_gt([_entity(0, 0, ["person", "bicycle"])])


def test_convert_gt_rows():
    ents = [_entity(3, 4, ["person"], bb=(-5.5, 2.0, 10.0, 30.0)),
            _entity(0, 0, ["reflection", "person"]),
            _entity(0, 2, ["crowd"])]
    rows = pp.convert_gt(ents)
    assert rows == [(1, 1, 2.0, 3.0, 5.0, 6.0, 1, 12, 1),
                    (1, 3, 2.0, 3.0, 5.0, 6.0, 1, 8, 1),
                    (4, 5, -5.5, 2.0, 10.0, 30.0, 1, 1, 1)]   # unclipped, ids + 1


def test_convert_gt_repeated_id():
    with pytest.raises(pp.RepeatedId):
        pp.convert_gt([_entity(1, 3, ["person"]), _entity(1, 3, ["crowd"])])
    pp.convert_gt([_entity(1, 3, ["person"]), _entity(2, 3, ["person"])])   # other frame: fine


def test_gt_text_format():
    txt = pp.gt_text([(1, 1, 2.0, 3.25, 5.0, 6.0, 1, 12, 1)])
    assert txt == "1,1,2.000,3.250,5.000,6.000,1,12,1\n"


def test_keyframe_rows():
    rows = [(2, 1, 0, 0, 1, 1, 1, 1, 1), (5, 1, 0, 0, 1, 1, 1, 1, 1), (5, 2, 0, 0, 1, 1, 1, 8, 1)]
    kf = pp.key_frames(rows)
    assert kf == [2, 5]
    assert pp.renumber(rows, kf) == [(1, 1, 0, 0, 1, 1, 1, 1, 1), (2, 1, 0, 0, 1, 1, 1, 1, 1),
                                     (2, 2, 0, 0, 1, 1, 1, 8, 1)]


# ---------------------------------------------------------------- eligibility / order

def test_eligible(tmp_path):
    vids = {"uid_vid_00001": (_anno("uid_vid_00001", 3, fps=23.976), 3),
            "uid_vid_00002": (_anno("uid_vid_00002", 3, fps=29.97), 3),
            "uid_vid_00003": (_anno("uid_vid_00003", 3, fps=15.0), 3),
            "uid_vid_00004": (_anno("uid_vid_00004", 3, fps=50.0), 3),
            "uid_vid_00005": (_anno("uid_vid_00005", 3, fps=25.0), None),   # no video
            "uid_vid_00006": (None, 3),                                     # no anno
            "uid_vid_00000": (_anno("uid_vid_00000", 3, fps=30.0), 3)}
    az, vz = _zips(tmp_path, vids)
    assert pp.eligible(az, vz) == ["uid_vid_00000", "uid_vid_00001", "uid_vid_00002"]


def test_sample_order():
    uids = [f"uid_vid_{i:05d}" for i in range(30)]
    shuffled = list(reversed(uids))
    got = pp.sample_order(shuffled)
    assert got == random.Random(20261209).sample(sorted(uids), 30)
    assert pp.sample_order(uids, seed=1) == random.Random(1).sample(uids, 30)


# ---------------------------------------------------------------- bbcheck

def test_bbcheck_anno():
    fps = 25.0
    ents = [_entity(0, 0, ["person"], bb=(0, 0, W, H), fps=fps),       # inside
            _entity(1, 0, ["person"], bb=(-1, 0, 5, 5), fps=fps),      # outside
            _entity(2, 0, ["person"], bb=(10, 10, 5, 5), fps=fps)]     # inside
    ents[2]["time"] += 7.0
    r = pp.bbcheck_anno(_anno("u", 3, fps=fps, entities=ents))
    assert r["n_boxes"] == 3
    assert r["frac_inside_xywh"] == pytest.approx(2 / 3)
    assert r["frac_positive_wh"] == 1.0
    assert r["max_time_err_ms"] == pytest.approx(7.0)
    assert r["max_frame_idx"] == 2 and r["number_of_frames"] == 3


def test_bbcheck_cli_guard(tmp_path, capsys, monkeypatch):
    vids = {f"uid_vid_{i:05d}": (_anno(f"uid_vid_{i:05d}", 3), 3) for i in range(3)}
    az, vz = _zips(tmp_path, vids)
    order = pp.sample_order(list(vids))
    args = ["bbcheck", "--anno-zip", str(az), "--videos-zip", str(vz), "--uids"]
    assert pp.main(args + [order[2]]) == 2           # position < 50: refused
    monkeypatch.setattr(pp, "SAMPLE_REACH", 2)
    assert pp.main(args + [order[2]]) == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["uid"] == order[2] and out["n_boxes"] == 3
    assert pp.main(args + [order[1]]) == 2


# ---------------------------------------------------------------- prepare

def _prep_args(tmp_path, az, vz, n, extra=()):
    return ["prepare", "--n", str(n), "--anno-zip", str(az), "--videos-zip", str(vz),
            "--out", str(tmp_path / "out"), "--kf-out", str(tmp_path / "kf"),
            "--manifest", str(tmp_path / "videos.txt"), "--skips", str(tmp_path / "skips.txt"),
            "--scratch", str(tmp_path / "scratch"), *extra]


def test_prepare_end_to_end(tmp_path, capsys):
    vids = {"uid_vid_00001": (_anno("uid_vid_00001", 4), 4),
            "uid_vid_00002": (_anno("uid_vid_00002", 5), 4),      # count mismatch -> skip
            "uid_vid_00003": (_anno("uid_vid_00003", 3, fps=23.976), 3),
            "uid_vid_00004": (_anno("uid_vid_00004", 3, entities=[
                _entity(0, 1, ["person"]), _entity(0, 1, ["person"])]), 3)}   # repeated id
    az, vz = _zips(tmp_path, vids)
    order = pp.sample_order(list(vids))
    assert pp.main(_prep_args(tmp_path, az, vz, 2)) == 0
    ok = [u for u in order if u in ("uid_vid_00001", "uid_vid_00003")]
    assert (tmp_path / "videos.txt").read_text() == "".join(u + "\n" for u in ok)
    skips = (tmp_path / "skips.txt").read_text()
    assert "uid_vid_00002\tframe count 4 != metadata 5" in skips
    assert "uid_vid_00004\trepeated id" in skips
    assert "uid_vid_00002" in capsys.readouterr().err
    out, kf = tmp_path / "out", tmp_path / "kf"
    u = "uid_vid_00001"
    imgs = sorted(p.name for p in (out / u / "img1").iterdir())
    assert imgs == [f"{t:08d}.jpg" for t in range(1, 5)]
    assert cv2.imread(str(out / u / "img1" / "00000001.jpg")).shape == (H, W, 3)
    assert (out / u / "gt" / "gt.txt").read_text() == (
        "1,1,2.000,3.000,5.000,6.000,1,1,1\n1,2,2.000,3.000,5.000,6.000,1,8,1\n"
        "3,1,2.000,3.000,5.000,6.000,1,12,1\n")
    ini = (out / u / "seqinfo.ini").read_text()
    assert ini == (f"[Sequence]\nname={u}\nimDir=img1\nframeRate=25.0\nseqLength=4\n"
                   f"imWidth={W}\nimHeight={H}\nimExt=.jpg\n")
    assert "frameRate=23.976\n" in (out / "uid_vid_00003" / "seqinfo.ini").read_text()
    keyf = json.loads((out / "keyframes.json").read_text())
    assert keyf == {"uid_vid_00001": [1, 3], "uid_vid_00003": [1, 3]}
    assert list(keyf) == sorted(keyf)
    assert (kf / u / "gt" / "gt.txt").read_text() == (
        "1,1,2.000,3.000,5.000,6.000,1,1,1\n1,2,2.000,3.000,5.000,6.000,1,8,1\n"
        "2,1,2.000,3.000,5.000,6.000,1,12,1\n")
    assert "seqLength=2\n" in (kf / u / "seqinfo.ini").read_text()
    assert sorted(p.name for p in out.iterdir()) == ["keyframes.json", "uid_vid_00001",
                                                     "uid_vid_00003"]
    assert not list((tmp_path / "scratch").iterdir())       # temp mp4 deleted
    assert not (tmp_path / "out.partial").exists() and not (tmp_path / "kf.partial").exists()


def test_prepare_start(tmp_path):
    vids = {f"uid_vid_{i:05d}": (_anno(f"uid_vid_{i:05d}", 3), 3) for i in range(3)}
    az, vz = _zips(tmp_path, vids)
    order = pp.sample_order(list(vids))
    assert pp.main(_prep_args(tmp_path, az, vz, 1, ["--start", "2"])) == 0
    assert (tmp_path / "videos.txt").read_text() == order[2] + "\n"


def _assert_no_output(tmp_path):
    for name in ("out", "kf", "videos.txt", "skips.txt", "out.partial", "kf.partial"):
        assert not (tmp_path / name).exists(), name


def test_prepare_unknown_label_stops_run(tmp_path):
    vids = {f"uid_vid_{i:05d}": (_anno(f"uid_vid_{i:05d}", 3), 3) for i in range(3)}
    bad = "uid_vid_00001"
    vids[bad] = (_anno(bad, 3, entities=[_entity(0, 0, ["person", "horse"])]), 3)
    az, vz = _zips(tmp_path, vids)
    assert pp.main(_prep_args(tmp_path, az, vz, 3)) == 1
    _assert_no_output(tmp_path)


def _limit_case(tmp_path, n_bad):
    """n_bad videos with a repeated id; the good one (uid_vid_00001, sorted rank 1) comes
    last in the sample order for 11 and 12 videos."""
    vids = {}
    for i in [0] + list(range(2, n_bad + 1)):
        vids[f"uid_vid_{i:05d}"] = (_anno(f"uid_vid_{i:05d}", 2, entities=[
            _entity(0, 0, ["person"]), _entity(0, 0, ["person"])]), 2)
    vids["uid_vid_00001"] = (_anno("uid_vid_00001", 3), 3)
    assert pp.sample_order(list(vids))[-1] == "uid_vid_00001"
    return _zips(tmp_path, vids)


def test_prepare_ten_skips_allowed(tmp_path):
    az, vz = _limit_case(tmp_path, 10)
    assert pp.main(_prep_args(tmp_path, az, vz, 1)) == 0
    lines = (tmp_path / "skips.txt").read_text().splitlines()
    assert lines[0] == "# start=0 n=1" and len(lines[1:]) == 10
    assert (tmp_path / "videos.txt").read_text() == "uid_vid_00001\n"


def test_prepare_skip_limit(tmp_path, capsys):
    az, vz = _limit_case(tmp_path, 11)
    assert pp.main(_prep_args(tmp_path, az, vz, 1)) == 1
    assert "skip limit: 11 skips > 10" in capsys.readouterr().err
    _assert_no_output(tmp_path)


def test_prepare_decode_mismatch_stops_run(tmp_path, monkeypatch):
    vids = {f"uid_vid_{i:05d}": (_anno(f"uid_vid_{i:05d}", 3), 3) for i in range(2)}
    az, vz = _zips(tmp_path, vids)
    real = pp.decode
    calls = []

    def fake(path, write_dir=None):
        calls.append(write_dir)
        hashes, shape = real(path, write_dir)
        if write_dir is None:            # pass B
            hashes = hashes[:-1] + ["0" * 64]
        return hashes, shape
    monkeypatch.setattr(pp, "decode", fake)
    assert pp.main(_prep_args(tmp_path, az, vz, 1)) == 1
    assert calls[0] is not None and calls[1] is None
    _assert_no_output(tmp_path)


def test_prepare_not_enough(tmp_path):
    vids = {"uid_vid_00001": (_anno("uid_vid_00001", 3), 3)}
    az, vz = _zips(tmp_path, vids)
    assert pp.main(_prep_args(tmp_path, az, vz, 2)) == 1
    _assert_no_output(tmp_path)


def test_prepare_refuses_existing_out(tmp_path):
    vids = {"uid_vid_00001": (_anno("uid_vid_00001", 3), 3)}
    az, vz = _zips(tmp_path, vids)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "x").write_text("x")
    assert pp.main(_prep_args(tmp_path, az, vz, 1)) == 2
    assert not (tmp_path / "videos.txt").exists()


def test_prepare_frame_idx_out_of_range_stops(tmp_path):
    vids = {"uid_vid_00001": (_anno("uid_vid_00001", 3, entities=[
        _entity(3, 0, ["person"])]), 3)}
    az, vz = _zips(tmp_path, vids)
    assert pp.main(_prep_args(tmp_path, az, vz, 1)) == 1
    _assert_no_output(tmp_path)


# ---------------------------------------------------------------- fix round 1

def test_unknown_label_checked_before_repeated_id():
    ents = [_entity(0, 0, ["person"]), _entity(0, 0, ["person"]), _entity(1, 1, ["dog"])]
    with pytest.raises(pp.UnknownLabel):
        pp.convert_gt(ents)


def _no_labels(e):
    del e["labels"]
    return e


def _with_labels(e, labels):
    e["labels"] = labels
    return e


@pytest.mark.parametrize("make", [
    lambda: _no_labels(_entity(0, 0, ["person"])),
    lambda: _with_labels(_entity(0, 0, []), {}),
    lambda: _with_labels(_entity(0, 0, []), {"person": 0}),
    lambda: _with_labels(_entity(0, 0, []), {"person": 2}),
    lambda: _with_labels(_entity(0, 0, []), {"person": "1"}),
    lambda: _with_labels(_entity(0, 0, []), {"person": 1.5}),
    lambda: _with_labels(_entity(0, 0, []), {"person": False}),
    lambda: _with_labels(_entity(0, 0, []), ["person"]),
])
def test_bad_label_values_raise(make):
    with pytest.raises(pp.UnknownLabel):
        pp.convert_gt([_entity(0, 1, ["person"]), make()])


def test_label_value_true_ok():
    assert pp.convert_gt([_with_labels(_entity(0, 0, []), {"crowd": True})])[0][7] == 8


def test_prepare_unknown_label_after_repeated_id_stops(tmp_path, capsys):
    uid = "uid_vid_00001"
    vids = {uid: (_anno(uid, 3, entities=[_entity(0, 0, ["person"]), _entity(0, 0, ["person"]),
                                          _entity(1, 1, ["dog"])]), 3)}
    az, vz = _zips(tmp_path, vids)
    assert pp.main(_prep_args(tmp_path, az, vz, 1)) == 1
    assert "unknown label" in capsys.readouterr().err
    _assert_no_output(tmp_path)


@pytest.mark.parametrize("labels", [None, {}, {"person": 0}])
def test_prepare_bad_label_value_stops(tmp_path, labels):
    uid = "uid_vid_00001"
    e = _entity(1, 1, ["person"])
    if labels is None:
        del e["labels"]
    else:
        e["labels"] = labels
    vids = {uid: (_anno(uid, 3, entities=[_entity(0, 0, ["person"]), e]), 3)}
    az, vz = _zips(tmp_path, vids)
    assert pp.main(_prep_args(tmp_path, az, vz, 1)) == 1
    _assert_no_output(tmp_path)


def test_prepare_data_path_mismatch_stops(tmp_path, capsys):
    uid = "uid_vid_00001"
    anno = _anno(uid, 3)
    anno["metadata"]["data_path"] = "uid_vid_00002.mp4"
    az, vz = _zips(tmp_path, {uid: (anno, 3)})
    assert pp.main(_prep_args(tmp_path, az, vz, 1)) == 1
    assert "data_path" in capsys.readouterr().err
    _assert_no_output(tmp_path)


def test_prepare_size_mismatch_stops(tmp_path, capsys):
    uid = "uid_vid_00001"
    anno = _anno(uid, 3)
    anno["metadata"]["resolution"] = {"height": H, "width": W + 2}
    az, vz = _zips(tmp_path, {uid: (anno, 3)})
    assert pp.main(_prep_args(tmp_path, az, vz, 1)) == 1
    assert "decoded size" in capsys.readouterr().err
    _assert_no_output(tmp_path)


def test_prepare_size_checked_on_every_frame(tmp_path, monkeypatch, capsys):
    uid = "uid_vid_00001"
    az, vz = _zips(tmp_path, {uid: (_anno(uid, 3), 3)})
    real = pp.decode

    def fake(path, write_dir=None):
        hashes, shapes = real(path, write_dir)
        return hashes, shapes | {(H + 1, W, 3)}          # one odd frame
    monkeypatch.setattr(pp, "decode", fake)
    assert pp.main(_prep_args(tmp_path, az, vz, 1)) == 1
    assert "decoded size" in capsys.readouterr().err
    _assert_no_output(tmp_path)


def test_decode_reports_every_shape(tmp_path):
    p = tmp_path / "v.mp4"
    _mp4(p, 3)
    hashes, shapes = pp.decode(p)
    assert len(hashes) == 3 and shapes == {(H, W, 3)}


def test_prepare_no_entities_stops(tmp_path, capsys):
    uid = "uid_vid_00001"
    az, vz = _zips(tmp_path, {uid: (_anno(uid, 3, entities=[]), 3)})
    assert pp.main(_prep_args(tmp_path, az, vz, 1)) == 1
    assert "no annotated entity" in capsys.readouterr().err
    _assert_no_output(tmp_path)


def test_prepare_duplicate_zip_member_stops(tmp_path, capsys):
    uid = "uid_vid_00001"
    az, vz = _zips(tmp_path, {uid: (_anno(uid, 3), 3)})
    with zipfile.ZipFile(vz, "a") as z:
        z.writestr(f"other/{uid}.mp4", b"x")
    assert pp.main(_prep_args(tmp_path, az, vz, 1)) == 1
    assert "two members" in capsys.readouterr().err
    _assert_no_output(tmp_path)


def test_extract_cleans_up_on_failure(tmp_path, monkeypatch):
    vz = tmp_path / "v.zip"
    with zipfile.ZipFile(vz, "w") as z:
        z.writestr("a.mp4", b"abc" * 1000)
    scratch = tmp_path / "scratch"

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(pp.shutil, "copyfileobj", boom)
    with pytest.raises(OSError):
        pp._extract(vz, "a.mp4", scratch)
    assert not list(scratch.iterdir())


@pytest.mark.parametrize("n", ["0", "-1"])
def test_prepare_n_must_be_positive(tmp_path, n):
    with pytest.raises(SystemExit) as ex:
        pp.main(_prep_args(tmp_path, tmp_path / "missing_a.zip", tmp_path / "missing_v.zip", 1)
                [:2] + [n] + _prep_args(tmp_path, tmp_path / "missing_a.zip",
                                        tmp_path / "missing_v.zip", 1)[3:])
    assert ex.value.code == 2
    _assert_no_output(tmp_path)


def test_skips_header_and_manifest_plain(tmp_path):
    vids = {f"uid_vid_{i:05d}": (_anno(f"uid_vid_{i:05d}", 3), 3) for i in range(3)}
    az, vz = _zips(tmp_path, vids)
    order = pp.sample_order(list(vids))
    assert pp.main(_prep_args(tmp_path, az, vz, 1, ["--start", "1"])) == 0
    assert (tmp_path / "skips.txt").read_text() == "# start=1 n=1\n"
    assert (tmp_path / "videos.txt").read_text() == order[1] + "\n"


def test_bbcheck_xyxy_reading():
    ents = [_entity(0, 0, ["person"], bb=(10, 10, 5, 5)),     # w < x and h < y
            _entity(1, 0, ["person"], bb=(10, 2, 5, 5)),      # only w < x
            _entity(2, 0, ["person"], bb=(1, 1, 5, 5)),
            _entity(2, 1, ["person"], bb=(20, 20, 3, 4))]     # w < x and h < y
    r = pp.bbcheck_anno(_anno("u", 3, entities=ents))
    assert r["frac_x2_lt_x1_and_y2_lt_y1"] == pytest.approx(0.5)


# ---------------------------------------------------------------- D25: visible GT, --stop

def _golden_vids():
    return {"uid_vid_00001": (_anno("uid_vid_00001", 4), 4),
            "uid_vid_00002": (_anno("uid_vid_00002", 5), 4),      # count mismatch -> skip
            "uid_vid_00003": (_anno("uid_vid_00003", 3, fps=23.976), 3),
            "uid_vid_00004": (_anno("uid_vid_00004", 3, entities=[
                _entity(0, 1, ["person"]), _entity(0, 1, ["person"])]), 3)}   # repeated id


def _tree_hashes(root):
    """{relative path: sha256} of every file prepare writes (out, kf, manifest, skips)."""
    out = {}
    for name in ("out", "kf", "kfv", "videos.txt", "skips.txt"):
        p = root / name
        files = [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file())
        for q in files:
            out[str(q.relative_to(root))] = hashlib.sha256(q.read_bytes()).hexdigest()
    return out

GOLDEN_NO_VISIBLE = {   # D24 code (7354aca) on _golden_vids(), prepare --n 2
    "kf/uid_vid_00001/gt/gt.txt": "6273ed3118803f5a7fd17f57824e981eb588a2fcf21a3924e1293bf6f1da9fc3",
    "kf/uid_vid_00001/seqinfo.ini": "62d2fa8511df837f8bc5b3305692061acb0e658ab56ee4352758b339f0295f31",
    "kf/uid_vid_00003/gt/gt.txt": "6273ed3118803f5a7fd17f57824e981eb588a2fcf21a3924e1293bf6f1da9fc3",
    "kf/uid_vid_00003/seqinfo.ini": "513c66a422bdc400a26a73658401f1dd435fbcc35da4f85077d266cd24bcc6be",
    "out/keyframes.json": "268957bfb2deafcc4934e119e0a5d8e05d46c4f11eb7a257a04cfc53a8d52a29",
    "out/uid_vid_00001/gt/gt.txt": "5973ff0d0eb6a417c601154c516d2d4831b33e9b2e1d33ccb9fff1114751f65f",
    "out/uid_vid_00001/img1/00000001.jpg": "bba56c3ed981989f485c4bd6fa57d171dbf5df6d265181602cbccca90bb64b5e",
    "out/uid_vid_00001/img1/00000002.jpg": "f4e9e11c920ad3d3589c4cf334828e58bf6071885fdb939999a5a29c4caa05df",
    "out/uid_vid_00001/img1/00000003.jpg": "cda090a21d014d56212d217d71d5a1badd78914bc3f0fcbdf3a95040d8d71b50",
    "out/uid_vid_00001/img1/00000004.jpg": "d0fd891ea69ddea6b9b57acbb247760ceb68c24dc9b66a82d8a9d8f5acd1ff7a",
    "out/uid_vid_00001/seqinfo.ini": "5a0b74e4e1d82e2a2c5489816330a43800872f44dfcf27d46b1f824b9c6556a4",
    "out/uid_vid_00003/gt/gt.txt": "5973ff0d0eb6a417c601154c516d2d4831b33e9b2e1d33ccb9fff1114751f65f",
    "out/uid_vid_00003/img1/00000001.jpg": "5e40e97c7ac18298f2f48570a48676ec74947e9f22a9cd1fc3e156ca4bcc731d",
    "out/uid_vid_00003/img1/00000002.jpg": "de9f4e8b22a03012835f711080c9fa86a84b0ca9b3ae58e1031cec6c239177ab",
    "out/uid_vid_00003/img1/00000003.jpg": "cb0c7ab87ede2a76374d684f51673117bb904f273376091b45cc7bc8f1e8032b",
    "out/uid_vid_00003/seqinfo.ini": "7fd26a9a50adaa11191112de0d3e15e158a9753502e0136960c0f0d2d9e9b7b5",
    "skips.txt": "5baced680b53c5ab7dec695934670e2e3265e14071c1fce807dfc9fa93543cec",
    "videos.txt": "0c4aac583682bb2b5049733360710ffe130fcbe5b9261a846d4eb9a9bfcdd661"
}


def _vis_zip(root, annos):
    """anno_visible.zip as PersonPath22 ships it: {uid: anno dict}."""
    p = root / "anno_visible.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("anno_visible_2022.json", "{}")
        z.writestr("anno_visible_2022/", "")
        for uid, anno in annos.items():
            z.writestr(f"anno_visible_2022/{uid}.mp4.json", json.dumps(anno))
    return p


def _vis_args(tmp_path, vis):
    return ["--visible-zip", str(vis), "--kfv-out", str(tmp_path / "kfv")]


def _assert_no_output_kfv(tmp_path):
    _assert_no_output(tmp_path)
    for name in ("kfv", "kfv.partial"):
        assert not (tmp_path / name).exists(), name


def test_visible_rows_on_amodal_key_frames(tmp_path):
    uid = "uid_vid_00001"
    amodal = [_entity(0, 0, ["person"]), _entity(4, 0, ["person"]), _entity(4, 1, ["crowd"])]
    visible = [_entity(0, 0, ["person"], bb=(1.0, 1.0, 2.0, 2.0)),
               _entity(4, 1, ["crowd"]), _entity(6, 0, ["person"])]
    kf = pp.key_frames(pp.convert_gt(amodal))
    assert kf == [1, 5]
    rows, dropped = pp.visible_kf_rows(visible, kf)
    assert rows == [(1, 1, 1.0, 1.0, 2.0, 2.0, 1, 1, 1), (2, 2, 2.0, 3.0, 5.0, 6.0, 1, 8, 1)]
    assert dropped == 1
    az, vz = _zips(tmp_path, {uid: (_anno(uid, 8, entities=amodal), 8)})
    vis = _vis_zip(tmp_path, {uid: _anno(uid, 8, entities=visible)})
    assert pp.main(_prep_args(tmp_path, az, vz, 1, _vis_args(tmp_path, vis))) == 0
    kfv = tmp_path / "kfv"
    assert (kfv / uid / "gt" / "gt.txt").read_text() == (
        "1,1,1.000,1.000,2.000,2.000,1,1,1\n2,2,2.000,3.000,5.000,6.000,1,8,1\n")
    assert (kfv / uid / "seqinfo.ini").read_text() == (tmp_path / "kf" / uid / "seqinfo.ini").read_text()
    assert "seqLength=2\n" in (kfv / uid / "seqinfo.ini").read_text()
    assert (kfv / "dropped.json").read_text() == '{"uid_vid_00001": 1}\n'
    assert sorted(p.name for p in kfv.iterdir()) == ["dropped.json", uid]
    assert not (tmp_path / "kfv.partial").exists()


def test_visible_repeated_id_skips_video(tmp_path, capsys):
    uids = [f"uid_vid_{i:05d}" for i in range(3)]
    order = pp.sample_order(uids)
    bad = order[0]
    az, vz = _zips(tmp_path, {u: (_anno(u, 3), 3) for u in uids})
    vis = {u: _anno(u, 3) for u in uids}
    vis[bad] = _anno(bad, 3, entities=[_entity(1, 2, ["person"]), _entity(1, 2, ["person"])])
    vz_vis = _vis_zip(tmp_path, vis)
    assert pp.main(_prep_args(tmp_path, az, vz, 2, _vis_args(tmp_path, vz_vis))) == 0
    assert (tmp_path / "videos.txt").read_text() == order[1] + "\n" + order[2] + "\n"
    skips = (tmp_path / "skips.txt").read_text()
    assert f"{bad}\tvisible repeated id (repeated id 2 in frame_idx 1)" in skips
    for tree in ("out", "kf", "kfv"):
        assert not (tmp_path / tree / bad).exists(), tree
    assert sorted(json.loads((tmp_path / "kfv" / "dropped.json").read_text())) == sorted(order[1:])


@pytest.mark.parametrize("amodal_repeated", [False, True])
def test_visible_unknown_label_stops_run(tmp_path, capsys, amodal_repeated):
    uids = [f"uid_vid_{i:05d}" for i in range(3)]
    order = pp.sample_order(uids)
    vids = {u: (_anno(u, 3), 3) for u in uids}
    if amodal_repeated:        # labels of both files are checked before any repeated-id skip
        vids[order[1]] = (_anno(order[1], 3, entities=[_entity(0, 0, ["person"]),
                                                       _entity(0, 0, ["person"])]), 3)
    az, vz = _zips(tmp_path, vids)
    vis = {u: _anno(u, 3) for u in uids}
    vis[order[1]] = _anno(order[1], 3, entities=[_entity(0, 0, ["person", "horse"])])
    vz_vis = _vis_zip(tmp_path, vis)
    assert pp.main(_prep_args(tmp_path, az, vz, 3, _vis_args(tmp_path, vz_vis))) == 1
    assert "unknown label" in capsys.readouterr().err
    _assert_no_output_kfv(tmp_path)


def test_visible_missing_json_stops_run(tmp_path, capsys):
    uids = [f"uid_vid_{i:05d}" for i in range(2)]
    order = pp.sample_order(uids)
    az, vz = _zips(tmp_path, {u: (_anno(u, 3), 3) for u in uids})
    vz_vis = _vis_zip(tmp_path, {order[0]: _anno(order[0], 3)})
    assert pp.main(_prep_args(tmp_path, az, vz, 2, _vis_args(tmp_path, vz_vis))) == 1
    assert "no visible JSON" in capsys.readouterr().err
    _assert_no_output_kfv(tmp_path)


def test_visible_data_path_mismatch_stops_run(tmp_path, capsys):
    uid = "uid_vid_00001"
    az, vz = _zips(tmp_path, {uid: (_anno(uid, 3), 3)})
    v = _anno(uid, 3)
    v["metadata"]["data_path"] = "uid_vid_00002.mp4"
    assert pp.main(_prep_args(tmp_path, az, vz, 1,
                              _vis_args(tmp_path, _vis_zip(tmp_path, {uid: v})))) == 1
    assert "visible metadata.data_path" in capsys.readouterr().err
    _assert_no_output_kfv(tmp_path)


def test_visible_frame_idx_out_of_range_stops_run(tmp_path, capsys):
    uid = "uid_vid_00001"
    az, vz = _zips(tmp_path, {uid: (_anno(uid, 3), 3)})
    v = _anno(uid, 3, entities=[_entity(3, 0, ["person"])])
    assert pp.main(_prep_args(tmp_path, az, vz, 1,
                              _vis_args(tmp_path, _vis_zip(tmp_path, {uid: v})))) == 1
    assert "visible frame_idx outside" in capsys.readouterr().err
    _assert_no_output_kfv(tmp_path)


def test_prepare_refuses_existing_kfv_out(tmp_path):
    uid = "uid_vid_00001"
    az, vz = _zips(tmp_path, {uid: (_anno(uid, 3), 3)})
    vis = _vis_zip(tmp_path, {uid: _anno(uid, 3)})
    (tmp_path / "kfv").mkdir()
    (tmp_path / "kfv" / "x").write_text("x")
    assert pp.main(_prep_args(tmp_path, az, vz, 1, _vis_args(tmp_path, vis))) == 2
    assert not (tmp_path / "videos.txt").exists() and not (tmp_path / "out").exists()


def test_without_visible_outputs_unchanged(tmp_path):
    az, vz = _zips(tmp_path, _golden_vids())
    assert pp.main(_prep_args(tmp_path, az, vz, 2)) == 0
    assert _tree_hashes(tmp_path) == GOLDEN_NO_VISIBLE


def test_visible_leaves_amodal_outputs_unchanged(tmp_path):
    vids = _golden_vids()
    az, vz = _zips(tmp_path, vids)
    vis = _vis_zip(tmp_path, {u: a for u, (a, _) in vids.items()})
    assert pp.main(_prep_args(tmp_path, az, vz, 2, _vis_args(tmp_path, vis))) == 0
    got = {k: v for k, v in _tree_hashes(tmp_path).items() if not k.startswith("kfv/")}
    assert got == GOLDEN_NO_VISIBLE
    for u in ("uid_vid_00001", "uid_vid_00003"):     # visible == amodal here
        assert (tmp_path / "kfv" / u / "gt" / "gt.txt").read_bytes() == \
            (tmp_path / "kf" / u / "gt" / "gt.txt").read_bytes()
    assert json.loads((tmp_path / "kfv" / "dropped.json").read_text()) == \
        {"uid_vid_00001": 0, "uid_vid_00003": 0}


def _stop_case(tmp_path):
    """3 videos; sample-order position 1 has a repeated id."""
    uids = [f"uid_vid_{i:05d}" for i in range(3)]
    order = pp.sample_order(uids)
    vids = {u: (_anno(u, 3), 3) for u in uids}
    vids[order[1]] = (_anno(order[1], 3, entities=[_entity(0, 0, ["person"]),
                                                   _entity(0, 0, ["person"])]), 3)
    return order, _zips(tmp_path, vids)


def test_stop_position_limits_skips(tmp_path, capsys):
    order, (az, vz) = _stop_case(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    assert pp.main(_prep_args(run, az, vz, 2, ["--stop", "2"])) == 1
    assert "not enough videos: 1 < 2" in capsys.readouterr().err
    _assert_no_output(run)
    ctrl = tmp_path / "ctrl"                      # without --stop position 2 replaces the skip
    ctrl.mkdir()
    assert pp.main(_prep_args(ctrl, az, vz, 2)) == 0
    assert (ctrl / "videos.txt").read_text() == order[0] + "\n" + order[2] + "\n"


def test_allow_fewer_writes_smaller_set(tmp_path):
    order, (az, vz) = _stop_case(tmp_path)
    assert pp.main(_prep_args(tmp_path, az, vz, 2, ["--stop", "2", "--allow-fewer"])) == 0
    assert (tmp_path / "videos.txt").read_text() == order[0] + "\n"
    skips = (tmp_path / "skips.txt").read_text().splitlines()
    assert skips[0] == "# start=0 n=2 stop=2"
    assert skips[1].startswith(order[1] + "\trepeated id")
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["keyframes.json", order[0]]
    assert list(json.loads((tmp_path / "out" / "keyframes.json").read_text())) == [order[0]]


def test_allow_fewer_with_no_video_stops(tmp_path, capsys):
    order, (az, vz) = _stop_case(tmp_path)
    assert pp.main(_prep_args(tmp_path, az, vz, 2,
                              ["--start", "1", "--stop", "2", "--allow-fewer"])) == 1
    assert "no video passed" in capsys.readouterr().err
    _assert_no_output(tmp_path)


def test_stop_enough_before_stop(tmp_path):
    order, (az, vz) = _stop_case(tmp_path)
    assert pp.main(_prep_args(tmp_path, az, vz, 1, ["--stop", "1"])) == 0
    assert (tmp_path / "videos.txt").read_text() == order[0] + "\n"
    assert (tmp_path / "skips.txt").read_text() == "# start=0 n=1 stop=1\n"


@pytest.mark.parametrize("extra,msg", [
    (["--visible-zip", "missing_visible.zip"], "--visible-zip and --kfv-out go together"),
    (["--kfv-out", "kfv"], "--visible-zip and --kfv-out go together"),
    (["--allow-fewer"], "--allow-fewer needs --stop"),
    (["--start", "2", "--stop", "2"], "--stop must be > --start"),
])
def test_visible_zip_without_kfv_out_is_usage_error(tmp_path, capsys, extra, msg):
    args = _prep_args(tmp_path, tmp_path / "missing_a.zip", tmp_path / "missing_v.zip", 1,
                      [x if x.startswith("-") or x.isdigit() else str(tmp_path / x) for x in extra])
    with pytest.raises(SystemExit) as ex:
        pp.main(args)
    assert ex.value.code == 2
    assert msg in capsys.readouterr().err
    _assert_no_output_kfv(tmp_path)


# ---- final-review fix: D25 options need an explicit --skips (never the D24 default) ----

@pytest.mark.parametrize("extra", [["--stop", "5"], ["--stop", "5", "--allow-fewer"],
                                   ["--visible-zip", "v.zip", "--kfv-out", "kfv"]])
def test_d25_options_need_explicit_skips(tmp_path, capsys, monkeypatch, extra):
    monkeypatch.chdir(tmp_path)
    args = [x for x in _prep_args(tmp_path, tmp_path / "missing_a.zip", tmp_path / "missing_v.zip", 1,
                                  [x if x.startswith("-") or x.isdigit() else str(tmp_path / x) for x in extra])]
    i = args.index("--skips")
    del args[i:i + 2]
    called = []
    monkeypatch.setattr(pp, "prepare", lambda a: called.append(a) or 0)
    with pytest.raises(SystemExit) as ex:
        pp.main(args)
    assert ex.value.code == 2 and "--skips" in capsys.readouterr().err and called == []
    assert not (tmp_path / "data_manifest").exists()
    pp.main(args + ["--skips", str(tmp_path / "s.txt")])   # explicit: accepted
    assert called[-1].skips == tmp_path / "s.txt"


def test_skips_default_unchanged_without_d25_options(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(pp, "prepare", lambda a: called.append(a) or 0)
    args = _prep_args(tmp_path, tmp_path / "a.zip", tmp_path / "v.zip", 1)
    i = args.index("--skips")
    del args[i:i + 2]
    assert pp.main(args) == 0
    assert called[-1].skips == Path("data_manifest/d24_pp22_skips.txt")
