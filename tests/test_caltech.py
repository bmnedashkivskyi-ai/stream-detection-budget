"""Tests for sdb.caltech (D27 Caltech Pedestrians preparation) on synthetic data; HTTP is faked."""
import hashlib
import json
import random
import struct
import zipfile
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest
import scipy.io as sio

from sdb import caltech as cal

URL = "https://example.invalid/data_and_labels.zip"


# ---------------------------------------------------------------- fake HTTP

class _Resp:
    def __init__(self, status, data=b"", headers=None):
        self.status, self._data, self.headers = status, data, headers or {}

    def read(self, n=-1):
        return self._data if n is None or n < 0 else self._data[:n]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeOpener:
    """Serves byte ranges of a local file at URL (GET with Range only; HEAD is an error).
    status=200 answers with the whole body; short=k truncates the k-th GET."""

    def __init__(self, path, status=206, short=None):
        self.path, self.status, self.short = Path(path), status, short
        self.gets, self.ua, self.methods = 0, set(), set()

    def __call__(self, req, timeout=None):
        self.methods.add(req.get_method())
        if req.get_method() != "GET":
            raise AssertionError(f"{req.get_method()} sent")
        self.ua.add(req.get_header("User-agent"))
        self.gets += 1
        data = self.path.read_bytes()
        if self.status != 206:
            return _Resp(self.status, data, {"Content-Length": str(len(data))})
        a, b = (int(v) for v in req.get_header("Range").split("=")[1].split("-"))
        chunk = data[a:b + 1]
        if self.short is not None and self.gets == self.short:
            chunk = chunk[:-1]
        return _Resp(206, chunk, {"Content-Range": f"bytes {a}-{b}/{len(data)}"})


def _archive(path, members):
    """members: [(name, bytes, compress_type)]."""
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("annotations/annotations/set06/V011.vbb", b"vbb")
        for name, data, ct in members:
            z.writestr(zipfile.ZipInfo(name), data, compress_type=ct)
    return path


def _payloads():
    rng = np.random.default_rng(0)
    return [("Train/set00/set00/V000.seq", rng.integers(0, 256, 300_000, dtype=np.uint8).tobytes(),
             zipfile.ZIP_DEFLATED),
            ("Test/set06/set06/V011.seq", bytes(range(256)) * 900, zipfile.ZIP_STORED),
            ("Test/set10/set10/V002.seq", b"tail" * 5000, zipfile.ZIP_DEFLATED)]


# ---------------------------------------------------------------- GetRangeFile

def test_getrange_reads_member_exactly(tmp_path):
    pays = _payloads()
    zp = _archive(tmp_path / "a.zip", pays)
    op = FakeOpener(zp)
    rf = cal.GetRangeFile(URL, opener=op)
    assert rf.size == zp.stat().st_size and rf.seekable()
    with zipfile.ZipFile(cal.io.BufferedReader(rf, buffer_size=1 << 14)) as z:
        for name, data, ct in pays:               # deflated, stored and the last member
            assert z.getinfo(name).compress_type == ct
            assert z.read(name) == data           # zipfile checks the CRC
    assert op.ua == {"curl/8"} and op.methods == {"GET"}
    sized = cal.GetRangeFile(URL, size=zp.stat().st_size, opener=FakeOpener(zp))
    assert sized.opener.gets == 0                 # no request for the size when it is given


def test_getrange_non206_raises(tmp_path):
    zp = _archive(tmp_path / "a.zip", _payloads())
    with pytest.raises(OSError):                  # size probe answered 200
        cal.GetRangeFile(URL, opener=FakeOpener(zp, status=200))
    rf = cal.GetRangeFile(URL, size=zp.stat().st_size, opener=FakeOpener(zp, status=200))
    with pytest.raises(OSError):
        rf.readinto(bytearray(100))


def test_getrange_short_read_raises(tmp_path):
    zp = _archive(tmp_path / "a.zip", _payloads())
    rf = cal.GetRangeFile(URL, size=zp.stat().st_size, opener=FakeOpener(zp, short=1))
    with pytest.raises(OSError):
        rf.readinto(bytearray(100))


def test_list_members_names(tmp_path):
    pays = _payloads()
    zp = _archive(tmp_path / "a.zip", pays)
    out = cal.list_members(URL, opener=FakeOpener(zp))
    assert sorted(out) == ["c00_V000", "c06_V011", "c10_V002"]
    assert out["c06_V011"] == {"member": "Test/set06/set06/V011.seq", "size": len(pays[1][1]),
                               "crc": zlib.crc32(pays[1][1])}


# ---------------------------------------------------------------- vbb

_FIELDS = ["id", "pos", "occl", "lock", "posv"]


def _write_vbb(path, frames, labels):
    """frames: per frame a list of (id, pos, posv, occl); labels: objLbl by id - 1. Layout as
    vbb.m saves it: A.objLists a 1 x nFrame cell of 1 x k struct arrays, A.objLbl a cell."""
    n = len(frames)
    cells = np.empty((1, n), dtype=object)
    for i, boxes in enumerate(frames):
        arr = np.zeros((1, len(boxes)), dtype=[(f, object) for f in _FIELDS])
        for j, (oid, pos, posv, occl) in enumerate(boxes):
            arr[0, j] = (float(oid), np.array(pos, float), float(occl), 0.0,
                         np.array(posv, float))
        cells[0, i] = arr
    lbl = np.empty((1, len(labels)), dtype=object)
    for k, s in enumerate(labels):
        lbl[0, k] = s
    path.parent.mkdir(parents=True, exist_ok=True)
    sio.savemat(path, {"A": {"nFrame": float(n), "objLists": cells, "objLbl": lbl,
                             "maxObj": float(len(labels))}}, format="5")
    return path


def _box(oid, x=10, y=20, occl=0, posv=(0, 0, 0, 0)):
    return (oid, [x, y, 30, 40], list(posv), occl)


def test_read_vbb_zero_one_many_boxes(tmp_path):
    frames = [[], [_box(1)], [_box(1, 11), _box(2, 50, occl=1, posv=(50, 20, 30, 20))], []]
    p = _write_vbb(tmp_path / "set00" / "V000.vbb", frames, ["person", "people"])
    n, objs, labels = cal.read_vbb(p)
    assert n == 4 and labels == ["person", "people"]
    assert [len(f) for f in objs] == [0, 1, 2, 0]
    assert objs[1][0] == {"id": 1, "pos": (10.0, 20.0, 30.0, 40.0), "posv": (0.0, 0.0, 0.0, 0.0),
                          "occl": 0}
    assert objs[2][1] == {"id": 2, "pos": (50.0, 20.0, 30.0, 40.0),
                          "posv": (50.0, 20.0, 30.0, 20.0), "occl": 1}


def _anno(root, sets):
    """sets: {(NN, VNNN): (frames, labels)} written as root/setNN/VNNN.vbb."""
    for (nn, v), (frames, labels) in sets.items():
        _write_vbb(root / f"set{nn}" / f"{v}.vbb", frames, labels)
    return root


def test_eligible_rule(tmp_path):
    two = [[_box(1), _box(2)] if i < 450 else [] for i in range(900)]        # 900 from 2 ids
    sets = {
        ("00", "V000"): ([[_box(1)] if i < 899 else [] for i in range(900)], ["person"]),  # 899
        ("00", "V001"): ([[_box(1)] for _ in range(900)], ["person"]),         # one id
        ("01", "V000"): (two, ["person", "person"]),                           # in
        ("01", "V001"): (two, ["person", "people"]),                           # people not counted
        ("02", "V003"): ([[_box(1), _box(2)] for _ in range(899)], ["person", "person"]),  # nFrame
        ("03", "V004"): ([[_box(1), _box(2)] if i >= 900 else [] for i in range(1500)],
                         ["person", "person"]),                                # boxes after 900
    }
    assert cal.eligible(_anno(tmp_path / "anno", sets)) == ["c01_V000"]


def test_sample_order_seed():
    x = ["c06_V011", "c00_V000", "c10_V002", "c01_V005"]
    assert cal.sample_order(x) == random.Random(20261223).sample(sorted(x), len(x))


# ---------------------------------------------------------------- seq

def _jpegs(n, w=640, h=480, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        img = np.full((h, w, 3), (k * 7) % 256, np.uint8)
        img[:8, :8] = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", img)
        assert ok
        out.append(buf.tobytes())
    return out


def _seq(jpegs, num_frames=None, image_format=201, w=640, h=480, marker=0xFEED, trailer=16):
    hdr = bytearray(1024)
    struct.pack_into("<I", hdr, 0, marker)
    n = len(jpegs) if num_frames is None else num_frames
    struct.pack_into("<9I", hdr, 548, w, h, 24, 8, w * h * 3, image_format, n, 0, w * h * 3)
    struct.pack_into("<d", hdr, 584, 30.303)
    body = b"".join(struct.pack("<I", len(j) + 4) + j + b"\x00" * trailer for j in jpegs)
    return bytes(hdr) + body


def test_parse_seq_roundtrip():
    js = _jpegs(3, 32, 24)
    hdr, frames = cal.parse_seq(_seq(js, w=32, h=24))
    assert frames == js
    assert hdr["width"] == 32 and hdr["height"] == 24 and hdr["imageFormat"] == 201
    assert hdr["numFrames"] == 3 and hdr["fps"] == pytest.approx(30.303)


def test_parse_seq_bad_marker_raises():
    js = _jpegs(2, 32, 24)
    with pytest.raises(cal.SeqError):
        cal.parse_seq(_seq(js, marker=0xBEEF))
    with pytest.raises(cal.SeqError):                       # not JPEG
        cal.parse_seq(_seq(js, image_format=100))
    with pytest.raises(cal.SeqError):                       # frame without FFD8 .. FFD9
        cal.parse_seq(_seq([js[0], js[1][:-2]]))
    with pytest.raises(cal.SeqError):                       # frame without FFD8
        cal.parse_seq(_seq([js[0], b"\x00\x00" + js[1][2:]]))
    with pytest.raises(cal.SeqError):                       # trailer not 16 bytes
        cal.parse_seq(_seq(js)[:-3])


def test_parse_seq_count_mismatch_raises():
    js = _jpegs(3, 32, 24)
    with pytest.raises(cal.SeqError):
        cal.parse_seq(_seq(js, num_frames=4))
    with pytest.raises(cal.SeqError):
        cal.parse_seq(_seq(js, num_frames=2))


# ---------------------------------------------------------------- GT

def test_vbb_to_mot_rows(tmp_path):
    frames = [[] for _ in range(901)]
    frames[0] = [(3, [10, 20, 30, 40], [0, 0, 0, 0], 0), (1, [5, 5, 10, 10], [0, 0, 0, 0], 0)]
    frames[1] = [(3, [10, 20, 30, 40], [10, 20, 30, 20], 1),       # occluded: half visible
                 (2, [1, 2, 3, 4], [0, 0, 0, 0], 1)]                # occl, no posv: vis 1
    frames[899] = [(4, [7, 8, 9, 10], [0, 0, 0, 0], 0)]
    frames[900] = [(3, [10, 20, 30, 40], [0, 0, 0, 0], 0)]         # frame 901: dropped
    labels = ["people", "person?", "person", "person-fa"]
    rows = cal.vbb_to_mot(_write_vbb(tmp_path / "v.vbb", frames, labels))
    assert rows == [(1, 1, 5, 5, 10, 10, 0, 8, 1.0),
                    (1, 3, 10, 20, 30, 40, 1, 1, 1.0),
                    (2, 2, 1, 2, 3, 4, 0, 8, 1.0),
                    (2, 3, 10, 20, 30, 40, 1, 1, 0.5),
                    (900, 4, 7, 8, 9, 10, 0, 8, 1.0)]


def test_vbb_to_mot_unknown_label_raises(tmp_path):
    frames = [[_box(1)], []]
    with pytest.raises(ValueError):
        cal.vbb_to_mot(_write_vbb(tmp_path / "v.vbb", frames, ["person", "cyclist"]))


# ---------------------------------------------------------------- prepare

def _gt_frames(n):
    return [[_box(1, 10 + i % 50), _box(2, 200), _box(3, 300)] if i < 900 else []
            for i in range(n)]


@pytest.fixture(scope="module")
def jpegs_905():
    return _jpegs(905)


def test_prepare_writes_layout(tmp_path, jpegs_905):
    anno = _anno(tmp_path / "anno", {("06", "V011"): (_gt_frames(905),
                                                      ["person", "person", "people"])})
    seqp = tmp_path / "c06_V011.seq"
    seqp.write_bytes(_seq(jpegs_905))
    out = tmp_path / "out"
    out.mkdir()
    assert cal.prepare_one("c06_V011", seqp, anno, out) is None
    seq = out / "c06_V011"
    jpgs = sorted((seq / "img1").glob("*.jpg"))
    assert len(jpgs) == 900 and jpgs[0].name == "00000001.jpg" and jpgs[-1].name == "00000900.jpg"
    assert all(p.read_bytes() == j for p, j in zip(jpgs, jpegs_905))
    info = (seq / "seqinfo.ini").read_text().splitlines()
    for kv in ("name=c06_V011", "frameRate=30", "seqLength=900", "imWidth=640",
               "imHeight=480", "imExt=.jpg"):
        assert kv in info
    gt = (seq / "gt" / "gt.txt").read_text().splitlines()
    assert len(gt) == 2700
    assert gt[0] == "1,1,10.000,20.000,30.000,40.000,1,1,1.0"
    assert gt[2] == "1,3,300.000,20.000,30.000,40.000,0,8,1.0"
    assert gt[-1].startswith("900,3,")


def test_prepare_skips_bad_seq(tmp_path, jpegs_905):
    anno = _anno(tmp_path / "anno", {("06", "V011"): (_gt_frames(905), ["person"] * 3)})
    out = tmp_path / "out"
    out.mkdir()
    bad = list(jpegs_905)
    bad[450] = bad[450][:-2]                                        # no FFD9
    small = _jpegs(905, 64, 48)                                     # wrong size
    for i, data in enumerate((_seq(bad), _seq(jpegs_905[:904]), _seq(small, w=640, h=480),
                              _seq(jpegs_905, marker=1))):
        seqp = tmp_path / f"s{i}.seq"
        seqp.write_bytes(data)
        reason = cal.prepare_one("c06_V011", seqp, anno, out)
        assert isinstance(reason, str) and reason, i
        assert list(out.iterdir()) == [], i
    seqp = tmp_path / "s904.seq"
    seqp.write_bytes(_seq(jpegs_905[:904]))
    assert "904" in cal.prepare_one("c06_V011", seqp, anno, out)    # count != vbb nFrame


def _prep_argv(tmp_path, anno, start=0, n=1, seq_manifest=None, shift_sets="none"):
    return ["prepare", "--start", str(start), "--n", str(n),
            "--members", str(tmp_path / "members.json"), "--anno-dir", str(anno),
            "--videos-dir", str(tmp_path / "videos"), "--out", str(tmp_path / "out"),
            "--manifest", str(tmp_path / "man.txt"), "--skips", str(tmp_path / "skips.txt"),
            "--shift-sets", shift_sets, "--shifts", str(tmp_path / "shifts.txt")] + (
        ["--seq-manifest", str(seq_manifest)] if seq_manifest is not None else [])


def _place_seqs(tmp_path, names, data):
    vids = tmp_path / "videos"
    vids.mkdir(exist_ok=True)
    members = {}
    for nm in names:
        (vids / f"{nm}.seq").write_bytes(data)
        nn, v = nm[1:3], nm[4:]
        members[nm] = {"member": f"Test/set{nn}/set{nn}/{v}.seq", "size": len(data),
                       "crc": zlib.crc32(data)}
    (tmp_path / "members.json").write_text(json.dumps({"url": URL, "members": members}))


def test_prepare_skip_limit(tmp_path):
    names = [f"c{k:02d}_V000" for k in range(11)]
    frames = _gt_frames(905)
    anno = _anno(tmp_path / "anno", {(nm[1:3], "V000"): (frames, ["person"] * 3)
                                     for nm in names})
    _place_seqs(tmp_path, names, _seq(_jpegs(3, 32, 24), marker=1))   # every seq is bad
    rc = cal.main(_prep_argv(tmp_path, anno), opener=FakeOpener(tmp_path / "none"))
    assert rc == 1
    for p in ("out", "out.partial", "man.txt", "skips.txt", "shifts.txt"):
        assert not (tmp_path / p).exists()


def test_prepare_cli_end_to_end(tmp_path, jpegs_905):
    names = ["c06_V011", "c07_V001"]
    anno = _anno(tmp_path / "anno", {(nm[1:3], nm[4:]): (_gt_frames(905), ["person"] * 3)
                                     for nm in names})
    data = _seq(jpegs_905)
    _place_seqs(tmp_path, names, data)
    shaf = tmp_path / "seq.sha256"
    rc = cal.main(_prep_argv(tmp_path, anno, start=1, n=1, seq_manifest=shaf),
                  opener=FakeOpener(tmp_path / "none"))
    assert rc == 0
    pick = cal.sample_order(names)[1]
    assert (tmp_path / "man.txt").read_text() == f"{pick}\n"
    assert (tmp_path / "skips.txt").read_text() == "# start=1 n=1\n"
    kf = json.loads((tmp_path / "out" / "keyframes.json").read_text())
    assert kf == {pick: list(range(1, 901))}
    assert shaf.read_text() == (f"{hashlib.sha256(data).hexdigest()}  "
                                f"{tmp_path / 'videos' / (pick + '.seq')}\n")
    assert cal.main(_prep_argv(tmp_path, anno), opener=FakeOpener(tmp_path / "none")) == 2


def test_prepare_unknown_label_exits_before_writing(tmp_path, jpegs_905):
    anno = _anno(tmp_path / "anno", {("06", "V011"): (_gt_frames(905),
                                                      ["person", "person", "cyclist"])})
    _place_seqs(tmp_path, ["c06_V011"], _seq(jpegs_905))
    rc = cal.main(_prep_argv(tmp_path, anno), opener=FakeOpener(tmp_path / "none"))
    assert rc == 1
    for p in ("out", "out.partial", "man.txt", "skips.txt", "shifts.txt"):
        assert not (tmp_path / p).exists()


def test_eligible_cli_prints(tmp_path, capsys):
    two = [[_box(1), _box(2)] if i < 450 else [] for i in range(900)]
    anno = _anno(tmp_path / "anno", {("01", "V000"): (two, ["person", "person"])})
    assert cal.main(["eligible", "--anno-dir", str(anno)]) == 0
    assert capsys.readouterr().out.splitlines() == ["1", "c01_V000"]


def test_align_is_motsynth_align():
    from sdb import motsynth
    assert cal.align_iou is motsynth.align_iou


# ---------------------------------------------------------------- fix round 1

def test_read_vbb_bad_pos_raises(tmp_path):
    for k, pos in enumerate(([1, 2, 3], [1, 2, 0, 40], [1, 2, 30, -4], [1, np.nan, 30, 40])):
        p = _write_vbb(tmp_path / f"b{k}.vbb", [[(1, pos, [1, 2, 3, 4], 1)]], ["person"])
        with pytest.raises(ValueError):
            cal.read_vbb(p)
    p = _write_vbb(tmp_path / "ok.vbb", [[(1, [1, 2, 3, 4], [1, 2, 3], 1)]], ["person"])
    _, objs, _ = cal.read_vbb(p)                    # a posv without 4 values stays lenient
    assert objs[0][0]["posv"] == (0.0, 0.0, 0.0, 0.0)
    assert cal.vbb_to_mot(p) == [(1, 1, 1, 2, 3, 4, 1, 1, 1.0)]


def test_vbb_to_mot_id_outside_objlbl_raises(tmp_path):
    frames = [[_box(1)] for _ in range(901)]
    frames[900] = [_box(2)]                         # past frame 900, still checked
    with pytest.raises(ValueError):
        cal.vbb_to_mot(_write_vbb(tmp_path / "v.vbb", frames, ["person"]))


def test_eligible_id_outside_objlbl_exits_1(tmp_path, capsys):
    two = [[_box(1), _box(2)] if i < 450 else [] for i in range(900)]
    anno = _anno(tmp_path / "anno", {("01", "V000"): (two, ["person"])})   # id 2 has no label
    with pytest.raises(ValueError):
        cal.eligible(anno)
    assert cal.main(["eligible", "--anno-dir", str(anno)]) == 1
    assert "STOP" in capsys.readouterr().err
    (tmp_path / "members.json").write_text(json.dumps({"members": {}}))
    assert cal.main(_prep_argv(tmp_path, anno), opener=FakeOpener(tmp_path / "none")) == 1
    for p in ("out", "out.partial", "man.txt", "skips.txt", "shifts.txt", "videos"):
        assert not (tmp_path / p).exists()


@pytest.mark.parametrize("bad", ["label", "pos"])
def test_prepare_bad_later_name_writes_nothing(tmp_path, bad):
    names = ["c06_V011", "c07_V001", "c08_V002"]
    later = cal.sample_order(names)[2]              # the run (n=1) would stop before it
    sets = {}
    for nm in names:
        frames, labels = _gt_frames(905), ["person"] * 3
        if nm == later and bad == "label":
            labels = ["person", "person", "cyclist"]
        if nm == later and bad == "pos":
            frames[904] = [(1, [10, 20, 0, 40], [0, 0, 0, 0], 0)]
        sets[(nm[1:3], nm[4:])] = (frames, labels)
    anno = _anno(tmp_path / "anno", sets)
    members = {nm: {"member": f"Test/set{nm[1:3]}/set{nm[1:3]}/{nm[4:]}.seq", "size": 1,
                    "crc": 0} for nm in names}
    (tmp_path / "members.json").write_text(json.dumps({"url": URL, "members": members}))
    shaf = tmp_path / "seq.sha256"
    shaf.write_text("recorded\n")
    op = FakeOpener(tmp_path / "none")
    rc = cal.main(_prep_argv(tmp_path, anno, n=1, seq_manifest=shaf), opener=op)
    assert rc == 1 and op.gets == 0                 # nothing fetched
    assert shaf.read_text() == "recorded\n"
    for p in ("out", "out.partial", "man.txt", "skips.txt", "shifts.txt", "videos"):
        assert not (tmp_path / p).exists()


# ---------------------------------------------------------------- Task 1b: per-set frame shift

def test_prepare_shift1_takes_next_seq_frame(tmp_path, jpegs_905):
    anno = _anno(tmp_path / "anno", {("01", "V000"): (_gt_frames(905), ["person"] * 3)})
    seqp = tmp_path / "c01_V000.seq"
    seqp.write_bytes(_seq(jpegs_905))
    out0, out1 = tmp_path / "out0", tmp_path / "out1"
    out0.mkdir()
    out1.mkdir()
    assert cal.prepare_one("c01_V000", seqp, anno, out0) is None
    assert cal.prepare_one("c01_V000", seqp, anno, out1, shift=1) is None
    s0, s1 = out0 / "c01_V000", out1 / "c01_V000"
    jpgs = sorted((s1 / "img1").glob("*.jpg"))
    assert len(jpgs) == 900
    assert jpgs[0].read_bytes() == jpegs_905[1]             # .seq frame 2
    assert jpgs[-1].read_bytes() == jpegs_905[900]          # .seq frame 901
    assert all(p.read_bytes() == jpegs_905[k + 1] for k, p in enumerate(jpgs))
    for f in ("gt/gt.txt", "seqinfo.ini"):
        assert (s1 / f).read_text() == (s0 / f).read_text()


def test_prepare_shift1_needs_901_frames(tmp_path):
    anno = _anno(tmp_path / "anno", {("01", "V000"): (_gt_frames(900), ["person"] * 3)})
    seqp = tmp_path / "s.seq"
    seqp.write_bytes(_seq(_jpegs(900)))
    out = tmp_path / "out"
    out.mkdir()
    reason = cal.prepare_one("c01_V000", seqp, anno, out, shift=1)
    assert isinstance(reason, str) and "901" in reason
    assert list(out.iterdir()) == []
    with pytest.raises(ValueError):
        cal.prepare_one("c01_V000", seqp, anno, out, shift=2)
    assert list(out.iterdir()) == []


@pytest.mark.parametrize("shift_sets", ["01,08", "none"])
def test_prepare_cli_shift_sets(tmp_path, jpegs_905, shift_sets):
    names = ["c01_V000", "c04_V002"]
    anno = _anno(tmp_path / "anno", {(nm[1:3], nm[4:]): (_gt_frames(905), ["person"] * 3)
                                     for nm in names})
    _place_seqs(tmp_path, names, _seq(jpegs_905))
    rc = cal.main(_prep_argv(tmp_path, anno, n=2, shift_sets=shift_sets),
                  opener=FakeOpener(tmp_path / "none"))
    assert rc == 0
    order = cal.sample_order(names)
    want = {"c01_V000": 1 if shift_sets == "01,08" else 0, "c04_V002": 0}
    assert (tmp_path / "man.txt").read_text() == "".join(f"{n}\n" for n in order)
    assert (tmp_path / "shifts.txt").read_text() == "".join(f"{n} {want[n]}\n" for n in order)
    for n in names:
        first = (tmp_path / "out" / n / "img1" / "00000001.jpg").read_bytes()
        assert first == jpegs_905[want[n]]


@pytest.mark.parametrize("bad", ["1,08", "abc", "", "01,", "NONE", "01,none"])
def test_prepare_cli_bad_shift_sets_exits_2(tmp_path, bad):
    with pytest.raises(SystemExit) as e:
        cal.main(_prep_argv(tmp_path, tmp_path / "anno", shift_sets=bad))
    assert e.value.code == 2


def test_prepare_cli_shifts_required(tmp_path):
    argv = _prep_argv(tmp_path, tmp_path / "anno")
    i = argv.index("--shifts")
    with pytest.raises(SystemExit) as e:
        cal.main(argv[:i] + argv[i + 2:])
    assert e.value.code == 2


# ---------------------------------------------------------------- final review: verify

def test_shift_sets_constant():
    assert cal.SHIFT_SETS == ("00", "01", "02", "06", "08")


def _verify_tree(tmp_path, jpegs, shifts):
    """Prepared tree (data/<name>) and seqs (videos/<name>.seq) for names with the given shifts;
    returns the verify argv."""
    names = list(shifts)
    anno = _anno(tmp_path / "anno", {(nm[1:3], nm[4:]): (_gt_frames(905), ["person"] * 3)
                                     for nm in names})
    vids, data = tmp_path / "videos", tmp_path / "data"
    vids.mkdir()
    data.mkdir()
    for nm in names:
        (vids / f"{nm}.seq").write_bytes(_seq(jpegs))
        assert cal.prepare_one(nm, vids / f"{nm}.seq", anno, data, shift=shifts[nm]) is None
    (tmp_path / "videos.txt").write_text("".join(f"{n}\n" for n in names))
    (tmp_path / "shifts.txt").write_text("".join(f"{n} {s}\n" for n, s in shifts.items()))
    return ["verify", "--videos", str(tmp_path / "videos.txt"), "--shifts",
            str(tmp_path / "shifts.txt"), "--data", str(data), "--videos-dir", str(vids)]


def _verify(argv, capsys):
    rc = cal.main(argv)
    err = capsys.readouterr().err
    assert (rc == 0) == ("VERIFY FAIL" not in err)
    return rc, err


def test_verify_correct_tree_passes(tmp_path, jpegs_905, capsys):
    argv = _verify_tree(tmp_path, jpegs_905, {"c04_V002": 0, "c08_V001": 1})
    assert _verify(argv, capsys)[0] == 0


def test_verify_shift_line_contradicts_shift_sets(tmp_path, jpegs_905, capsys):
    argv = _verify_tree(tmp_path, jpegs_905, {"c04_V002": 1, "c08_V001": 1})  # 04 is not shifted
    rc, err = _verify(argv, capsys)
    assert rc == 1 and "c04_V002" in err


def test_verify_unshifted_tree_for_shift_set_fails(tmp_path, jpegs_905, capsys):
    argv = _verify_tree(tmp_path, jpegs_905, {"c04_V002": 0, "c08_V001": 0})
    sh = tmp_path / "shifts.txt"                     # the shifts file claims 1, the frames are shift 0
    sh.write_text("c04_V002 0\nc08_V001 1\n")
    rc, err = _verify(argv, capsys)
    assert rc == 1 and "c08_V001" in err and "frame" in err
    sh.write_text("c04_V002 0\nc08_V001 0\n")        # consistent with the tree, not with SHIFT_SETS
    rc, err = _verify(argv, capsys)
    assert rc == 1 and "c08_V001" in err


def test_verify_names_mismatch_fails(tmp_path, jpegs_905, capsys):
    argv = _verify_tree(tmp_path, jpegs_905, {"c04_V002": 0, "c08_V001": 1})
    sh = tmp_path / "shifts.txt"
    for text in ("c08_V001 1\nc04_V002 0\n",                     # order
                 "c04_V002 0\n",                                  # missing
                 "c04_V002 0\nc08_V001 1\nc06_V011 1\n",          # extra
                 "c04_V002 0\nc08_V001 1 x\n",                    # malformed
                 "c04_V002 0\nc08_V001 2\n"):                     # not 0/1
        sh.write_text(text)
        assert _verify(argv, capsys)[0] == 1, text


def test_verify_extra_or_changed_frame_fails(tmp_path, jpegs_905, capsys):
    argv = _verify_tree(tmp_path, jpegs_905, {"c04_V002": 0, "c08_V001": 1})
    img = tmp_path / "data" / "c04_V002" / "img1"
    (img / "00000901.jpg").write_bytes(jpegs_905[900])
    rc, err = _verify(argv, capsys)
    assert rc == 1 and "901" in err
    (img / "00000901.jpg").unlink()
    (img / "00000450.jpg").write_bytes(jpegs_905[451])
    assert _verify(argv, capsys)[0] == 1
    (img / "00000450.jpg").unlink()
    rc, err = _verify(argv, capsys)
    assert rc == 1 and "00000450" in err


def test_verify_missing_shifts_file_fails(tmp_path, jpegs_905, capsys):
    argv = _verify_tree(tmp_path, jpegs_905, {"c04_V002": 0})
    (tmp_path / "shifts.txt").unlink()
    assert _verify(argv, capsys)[0] == 1
