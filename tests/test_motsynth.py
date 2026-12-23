"""Tests for sdb.motsynth (D26 MOTSynth preparation) on synthetic zips; HTTP is faked."""
import email.utils
import hashlib
import io
import json
import random
import zipfile
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from sdb import motsynth as ms

W, H = 32, 24
URL = "https://example.invalid/MOTSynth_1.zip"


# ---------------------------------------------------------------- fake HTTP

class _Resp:
    def __init__(self, status, data=b"", headers=None):
        self.status, self._data, self.headers = status, data, headers or {}

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeOpener:
    """Serves byte ranges of local files; urls: {url: path}. short=k truncates the k-th GET;
    fail_after=k raises OSError on the k-th and later GETs; fail_in=(lo, hi) raises on a GET
    starting in [lo, hi) and short_in=(lo, hi) truncates it; status overrides the GET status."""

    def __init__(self, urls, short=None, fail_after=None, status=206, fail_in=None,
                 short_in=None):
        self.urls, self.short, self.fail_after, self.status = urls, short, fail_after, status
        self.fail_in, self.short_in = fail_in, short_in
        self.gets, self.ua = 0, set()

    def __call__(self, req, timeout=None):
        self.ua.add(req.get_header("User-agent"))
        data = Path(self.urls[req.full_url]).read_bytes()
        if req.get_method() == "HEAD":
            return _Resp(200, b"", {"Content-Length": str(len(data)),
                                    "Last-Modified": email.utils.formatdate(0, usegmt=True)})
        self.gets += 1
        if self.fail_after is not None and self.gets >= self.fail_after:
            raise OSError("connection reset")
        a, b = (int(v) for v in req.get_header("Range").split("=")[1].split("-"))
        if self.fail_in is not None and self.fail_in[0] <= a < self.fail_in[1]:
            raise OSError("connection reset")
        chunk = data[a:b + 1]
        if self.short_in is not None and self.short_in[0] <= a < self.short_in[1]:
            chunk = chunk[:-1]
        if self.short is not None and self.gets == self.short:
            chunk = chunk[:-1]
        return _Resp(self.status, chunk)


def _archive(path, members):
    """members: [(name, bytes, compress_type)]."""
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("MOTSynth_1/", "")
        for name, data, ct in members:
            z.writestr(zipfile.ZipInfo(name), data, compress_type=ct)
    return path


def _payloads():
    rng = np.random.default_rng(0)
    return [("MOTSynth_1/000.mp4", rng.integers(0, 256, 300_000, dtype=np.uint8).tobytes(),
             zipfile.ZIP_DEFLATED),
            ("MOTSynth_1/001.mp4", bytes(range(256)) * 900, zipfile.ZIP_STORED),
            ("MOTSynth_1/002.mp4", b"tail" * 5000, zipfile.ZIP_DEFLATED)]


# ---------------------------------------------------------------- RangeFile

def test_rangefile_reads_member_exactly(tmp_path):
    pays = _payloads()
    zp = _archive(tmp_path / "a.zip", pays)
    op = FakeOpener({URL: zp})
    rf = ms.RangeFile(URL, opener=op)
    assert rf.size == zp.stat().st_size
    with zipfile.ZipFile(io.BufferedReader(rf, buffer_size=1 << 14)) as z:
        for name, data, ct in pays:               # deflated, stored and the last member
            assert z.getinfo(name).compress_type == ct
            assert z.read(name) == data           # zipfile checks the CRC
    assert op.ua == {"curl/8"}


def test_rangefile_short_read_raises(tmp_path):
    zp = _archive(tmp_path / "a.zip", _payloads())
    rf = ms.RangeFile(URL, opener=FakeOpener({URL: zp}, short=1))
    buf = bytearray(100)
    with pytest.raises(OSError):
        rf.readinto(buf)


def test_rangefile_non_206_raises(tmp_path):
    zp = _archive(tmp_path / "a.zip", _payloads())
    rf = ms.RangeFile(URL, opener=FakeOpener({URL: zp}, status=200))
    with pytest.raises(OSError):
        rf.readinto(bytearray(100))


def test_list_members_maps_ids(tmp_path):
    pays = _payloads()
    z1 = _archive(tmp_path / "1.zip", pays[:2])
    z2 = _archive(tmp_path / "2.zip", [("MOTSynth_2/007.mp4", b"x" * 10, zipfile.ZIP_STORED)])
    archives = {"MOTSynth_1.zip": URL, "MOTSynth_2.zip": URL + "2"}
    out = ms.list_members(archives, opener=FakeOpener({URL: z1, URL + "2": z2}))
    assert sorted(out) == ["000", "001", "007"]
    assert out["001"] == {"archive": "MOTSynth_1.zip", "member": "MOTSynth_1/001.mp4",
                          "size": len(pays[1][1]), "crc": zlib.crc32(pays[1][1])}
    assert out["007"]["archive"] == "MOTSynth_2.zip"


def test_list_members_duplicate_id_raises(tmp_path):
    z1 = _archive(tmp_path / "1.zip", [("MOTSynth_1/007.mp4", b"x", zipfile.ZIP_STORED)])
    z2 = _archive(tmp_path / "2.zip", [("MOTSynth_2/007.mp4", b"y", zipfile.ZIP_STORED)])
    with pytest.raises(ValueError):
        ms.list_members({"a": URL, "b": URL + "2"},
                        opener=FakeOpener({URL: z1, URL + "2": z2}))


def test_sample_order_seed():
    ids = ["000", "001", "002"]
    assert ms.sample_order(["002", "000", "001"]) == random.Random(20261218).sample(ids, 3)


def test_eligible_needs_both(tmp_path):
    az = _anno_zip(tmp_path / "anno.zip", {"000": "1,0,1,1,2,2,1,1,1\n", "005": "x"})
    members = {"000": {}, "001": {}}
    assert ms.eligible(members, az) == ["000"]


# ---------------------------------------------------------------- fetch

def _members_for(pays, archive="MOTSynth_1.zip"):
    return {Path(n).stem: {"archive": archive, "member": n, "size": len(d),
                           "crc": zlib.crc32(d)} for n, d, _ in pays}


def test_fetch_writes_and_reuses(tmp_path):
    pays = _payloads()
    zp = _archive(tmp_path / "a.zip", pays)
    members = _members_for(pays)
    dest = tmp_path / "videos"
    op = FakeOpener({URL: zp})
    p, sha = ms.fetch("001", members, dest, opener=op, archives={"MOTSynth_1.zip": URL})
    assert p == dest / "001.mp4" and p.read_bytes() == pays[1][1]
    assert sha == hashlib.sha256(pays[1][1]).hexdigest()
    assert not list(dest.glob("*.partial"))
    boom = FakeOpener({URL: zp}, fail_after=1)       # any request would fail
    p2, sha2 = ms.fetch("001", members, dest, opener=boom, archives={"MOTSynth_1.zip": URL},
                        sha=sha)
    assert (p2, sha2) == (p, sha) and boom.gets == 0
    with pytest.raises(ms.FetchError):                 # recorded sha differs
        ms.fetch("001", members, dest, opener=boom, archives={"MOTSynth_1.zip": URL},
                 sha="0" * 64)


def test_fetch_partial_not_left_on_error(tmp_path):
    pays = _payloads()
    zp = _archive(tmp_path / "a.zip", pays)
    members = _members_for(pays)
    dest = tmp_path / "videos"
    seen = []
    real_open = open

    def spy(path, *a, **k):                      # record that the .partial was created
        if str(path).endswith(".partial"):
            seen.append(Path(path))
        return real_open(path, *a, **k)

    mid = (1_000, 290_000)                       # inside member 000's data, past its header
    for op in (FakeOpener({URL: zp}, fail_in=mid), FakeOpener({URL: zp}, short_in=mid)):
        seen.clear()
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("builtins.open", spy)
            with pytest.raises(ms.FetchError):
                ms.fetch("000", members, dest, opener=op, archives={"MOTSynth_1.zip": URL},
                         buffer_size=1 << 12)
        assert seen == [dest / "000.mp4.partial"]   # failed mid-member, after the write began
        assert list(dest.iterdir()) == []


def test_fetch_crc_mismatch_raises(tmp_path):
    pays = _payloads()
    zp = _archive(tmp_path / "a.zip", pays)
    members = _members_for(pays)
    members["002"]["crc"] ^= 1                          # recorded crc disagrees with the zip
    with pytest.raises(ms.FetchError):
        ms.fetch("002", members, tmp_path / "v", opener=FakeOpener({URL: zp}),
                 archives={"MOTSynth_1.zip": URL})
    assert list((tmp_path / "v").iterdir()) == []


# ---------------------------------------------------------------- GT

def test_convert_gt_classes_and_ids():
    text = ("1,0,10,20,30,40,1,1,0.5,-1.0,2.0,3.0\n"
            "1,3,11,21,31,41,0,8,0.25,-1.0,2.0,3.0\n"
            "900,0,12,22,32,42,1,1,1.0,0,0,0\n"
            "901,0,13,23,33,43,1,1,1.0,0,0,0\n")
    rows = ms.convert_gt(text)
    assert rows[0] == (1, 1, 10, 20, 30, 40, 1, 1, 0.5)
    assert rows[1] == (1, 4, 11, 21, 31, 41, 0, 8, 0.25)
    assert [r[0] for r in rows] == [1, 1, 900]


def test_convert_gt_unknown_class_raises():
    with pytest.raises(ValueError):
        ms.convert_gt("1,0,10,20,30,40,1,8,0.5,0,0,0\n")
    with pytest.raises(ValueError):
        ms.convert_gt("1,0,10,20,30,40,1,2,0.5,0,0,0\n")


def test_convert_gt_repeated_id_raises():
    with pytest.raises(ValueError):
        ms.convert_gt("1,0,10,20,30,40,1,1,0.5,0,0,0\n1,0,11,20,30,40,1,1,0.5,0,0,0\n")


def test_gt_ok_span():
    row = "{t},0,1,1,2,2,1,1,1,0,0,0\n"
    ok = ms.parse_gt(row.format(t=1) + row.format(t=1800))
    assert ms.gt_ok_span(ok)
    assert not ms.gt_ok_span(ms.parse_gt(row.format(t=3) + row.format(t=1800)))
    assert not ms.gt_ok_span(ms.parse_gt(row.format(t=1) + row.format(t=899)))
    assert ms.gt_ok_span(ms.parse_gt(row.format(t=1) + row.format(t=900)))


# ---------------------------------------------------------------- prepare

def _gt(first=1, last=1800):
    return "".join(f"{t},0,2,3,5,6,1,1,0.9,0,0,0\n{t},1,4,4,5,6,0,8,0.1,0,0,0\n"
                   for t in range(first, last + 1))


def _anno_zip(path, gts):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mot_annotations/", "")
        for nnn, gt in gts.items():
            z.writestr(f"mot_annotations/{nnn}/gt/gt.txt", gt)
            z.writestr(f"mot_annotations/{nnn}/seqinfo.ini", "[Sequence]\n")
    return path


def _mp4(path, n, seed=0):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (W, H))
    rng = np.random.default_rng(seed)
    for _ in range(n):
        w.write(rng.integers(0, 255, (H, W, 3), dtype=np.uint8))
    w.release()
    return path


@pytest.fixture(scope="module")
def mp4_905(tmp_path_factory):
    return _mp4(tmp_path_factory.mktemp("v") / "v.mp4", 905)


def test_prepare_skips_short_gt(tmp_path, mp4_905):
    az = _anno_zip(tmp_path / "anno.zip", {"010": _gt(1, 899)})
    out = tmp_path / "out"
    out.mkdir()
    reason = ms.prepare_one("010", mp4_905, az, out)
    assert isinstance(reason, str) and "899" in reason
    assert list(out.iterdir()) == []


def test_prepare_skips_late_start(tmp_path, mp4_905):
    az = _anno_zip(tmp_path / "anno.zip", {"010": _gt(3, 1800)})
    out = tmp_path / "out"
    out.mkdir()
    assert isinstance(ms.prepare_one("010", mp4_905, az, out), str)
    assert list(out.iterdir()) == []


def test_prepare_skips_few_frames(tmp_path):
    az = _anno_zip(tmp_path / "anno.zip", {"010": _gt()})
    out = tmp_path / "out"
    out.mkdir()
    reason = ms.prepare_one("010", _mp4(tmp_path / "s.mp4", 50), az, out)
    assert isinstance(reason, str) and "50" in reason
    assert list(out.iterdir()) == []


def test_prepare_writes_layout(tmp_path, mp4_905):
    az = _anno_zip(tmp_path / "anno.zip", {"010": _gt()})
    out = tmp_path / "out"
    out.mkdir()
    assert ms.prepare_one("010", mp4_905, az, out) is None
    seq = out / "ms010"
    jpgs = sorted((seq / "img1").glob("*.jpg"))
    assert len(jpgs) == 900 and jpgs[0].name == "00000001.jpg" and jpgs[-1].name == "00000900.jpg"
    info = (seq / "seqinfo.ini").read_text()
    for kv in ("name=ms010", "frameRate=20", "seqLength=900", f"imWidth={W}",
               f"imHeight={H}", "imExt=.jpg"):
        assert kv in info.splitlines()
    gt = (seq / "gt" / "gt.txt").read_text().splitlines()
    assert len(gt) == 1800
    assert gt[0] == "1,1,2.000,3.000,5.000,6.000,1,1,0.9"
    assert gt[1] == "1,2,4.000,4.000,5.000,6.000,0,8,0.1"
    assert gt[-1].startswith("900,")


def _prep_args(tmp_path, members, az, start=0, n=1, mp4_manifest=None):
    mj = tmp_path / "members.json"
    mj.write_text(json.dumps({"archives": {}, "members": members}))
    argv = ["prepare", "--start", str(start), "--n", str(n), "--members", str(mj),
            "--anno-zip", str(az), "--videos-dir", str(tmp_path / "videos"),
            "--out", str(tmp_path / "out"), "--manifest", str(tmp_path / "man.txt"),
            "--skips", str(tmp_path / "skips.txt")]
    if mp4_manifest is not None:
        argv += ["--mp4-manifest", str(mp4_manifest)]
    return argv


def test_prepare_skip_limit(tmp_path):
    ids = [f"{i:03d}" for i in range(11)]
    az = _anno_zip(tmp_path / "anno.zip", {i: _gt(1, 899) for i in ids})
    members = {i: {"archive": "MOTSynth_1.zip", "member": f"MOTSynth_1/{i}.mp4", "size": 1,
                   "crc": 0} for i in ids}
    rc = ms.main(_prep_args(tmp_path, members, az), opener=FakeOpener({}))
    assert rc == 1
    for p in ("out", "out.partial", "man.txt", "skips.txt"):
        assert not (tmp_path / p).exists()


def test_prepare_cli_end_to_end(tmp_path, mp4_905):
    """Two eligible ids; the mp4s already sit in --videos-dir (no HTTP), one GT too short."""
    data = mp4_905.read_bytes()
    vids = tmp_path / "videos"
    vids.mkdir()
    for i in ("004", "009"):
        (vids / f"{i}.mp4").write_bytes(data)
    az = _anno_zip(tmp_path / "anno.zip", {"004": _gt(), "009": _gt(1, 899)})
    members = {i: {"archive": "MOTSynth_1.zip", "member": f"MOTSynth_1/{i}.mp4",
                   "size": len(data), "crc": zlib.crc32(data)} for i in ("004", "009")}
    shaf = tmp_path / "mp4.sha256"
    rc = ms.main(_prep_args(tmp_path, members, az, n=1, mp4_manifest=shaf),
                 opener=FakeOpener({}))
    assert rc == 0
    order = ms.sample_order(["004", "009"])
    assert (tmp_path / "man.txt").read_text() == "ms004\n"
    skips = (tmp_path / "skips.txt").read_text()
    assert skips.startswith("# start=0 n=1\n")
    assert ("ms009\t" in skips) == (order[0] == "009")
    kf = json.loads((tmp_path / "out" / "keyframes.json").read_text())
    assert kf == {"ms004": list(range(1, 901))}
    assert shaf.read_text() == f"{hashlib.sha256(data).hexdigest()}  {vids / '004.mp4'}\n"
    assert ms.main(_prep_args(tmp_path, members, az), opener=FakeOpener({})) == 2  # out not empty


def test_prepare_fetch_error_exits_nonzero(tmp_path):
    pays = _payloads()
    zp = _archive(tmp_path / "a.zip", pays)
    az = _anno_zip(tmp_path / "anno.zip", {"000": _gt()})
    members = _members_for(pays[:1])
    argv = _prep_args(tmp_path, members, az)
    rc = ms.main(argv, opener=FakeOpener({ms.ARCHIVES["MOTSynth_1.zip"]: zp}, fail_after=2))
    assert rc == 1
    assert list((tmp_path / "videos").iterdir()) == []
    for p in ("out", "out.partial", "man.txt", "skips.txt"):
        assert not (tmp_path / p).exists()


# ---------------------------------------------------------------- align

def test_align_iou_prefers_true_offset(tmp_path):
    n = 30
    gt_lines, boxes, scores, frame = [], [], [], []
    for t in range(1, n + 1):
        x, y = 10 + 7 * t, 20 + 3 * t                    # moves enough to separate offsets
        gt_lines.append(f"{t},1,{x},{y},20,40,1,1,1.0")
        gt_lines.append(f"{t},2,500,500,20,40,0,8,1.0")    # distractor: not scored
        boxes.append([x, y, x + 20, y + 40]); scores.append(0.9); frame.append(t)
        boxes.append([0, 0, 5, 5]); scores.append(0.3); frame.append(t)   # below 0.6
    gt = tmp_path / "gt.txt"
    gt.write_text("\n".join(gt_lines) + "\n")
    npz = tmp_path / "d.npz"
    np.savez(npz, boxes=np.array(boxes, np.float32), scores=np.array(scores, np.float32),
             frame=np.array(frame, np.int32), n_frames=np.int32(n),
             ms_per_frame=np.zeros(n, np.float32))
    res = ms.align_iou(npz, gt)
    assert sorted(res) == [-2, -1, 0, 1, 2]
    assert res[0] == pytest.approx(1.0)
    assert max(res, key=res.get) == 0 and res[1] < 1.0 and res[-1] < 1.0


def test_align_cli_prints(tmp_path, capsys):
    gt = tmp_path / "gt.txt"
    gt.write_text("".join(f"{t},1,{5 * t},0,10,10,1,1,1\n" for t in range(1, 11)))
    npz = tmp_path / "d.npz"
    np.savez(npz, boxes=np.array([[5 * t, 0, 5 * t + 10, 10] for t in range(1, 11)], np.float32),
             scores=np.full(10, 0.9, np.float32), frame=np.arange(1, 11, dtype=np.int32),
             n_frames=np.int32(10), ms_per_frame=np.zeros(10, np.float32))
    assert ms.main(["align", "--dets", str(npz), "--gt", str(gt)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [l.split()[0] for l in lines[:5]] == [f"offset={o}" for o in range(-2, 3)]
    assert lines[-1] == "best=0"


def test_align_cli_tie_prefers_zero(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ms, "align_iou", lambda d, g: {-2: 0.1, -1: 0.5, 0: 0.5, 1: 0.2, 2: 0.0})
    assert ms.main(["align", "--dets", str(tmp_path / "d.npz"), "--gt", str(tmp_path / "g.txt")]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "best=0"
