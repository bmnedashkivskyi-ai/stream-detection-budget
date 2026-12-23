"""D27: Caltech Pedestrians preparation (range reader, eligibility, .seq parser, MOT GT, alignment).

Source: data_and_labels.zip on data.caltech.edu (URL), members `{Train,Test}/setNN/setNN/VNNN.seq`,
read over HTTP byte ranges (GetRangeFile: GET only, never HEAD, since the URL redirects to an
object store that refuses HEAD; the size comes from the Content-Range of a GET `bytes=0-0`; every
read is a GET with `Range: bytes=a-b`; User-Agent `curl/8`, nothing else identifying; a status
other than 206 or a short read raises OSError before any body is streamed). The annotations
`setNN/VNNN.vbb` are on disk (--anno-dir). Sequence name `cNN_VNNN` (set06/V011 -> c06_V011).

CLI `list --out JSON`: reads the archive's central directory and writes {"url", "content_length",
"members": {name: {member, size, crc}}}.

read_vbb: scipy.io.loadmat(squeeze_me=True) of the vbb struct A; a frame with one box comes back
as a bare struct and an empty frame as an empty array, both are normalised to lists. pos must be 4
finite values with w * h > 0 (else ValueError); a posv without 4 values reads as (0, 0, 0, 0).

eligible (OC-197): .vbb nFrame >= 900 and vbb frames 0..899 hold >= 900 `person` boxes from >= 2
distinct `person` ids; names sorted; a box id outside objLbl or a bad pos is a ValueError. sample_order: random.Random(20261223).sample(sorted, len).
CLI `eligible --anno-dir DIR` prints the count, then the names.

parse_seq (OC-198): Norpix header of 1,024 B (uint32 0xFEED at 0; at 548 nine uint32 width,
height, bitDepth, bitDepthReal, sizeBytes, imageFormat, numFrames, pad, trueImageSize; float64
fps at 584); imageFormat 201 (JPEG); frame k: uint32 n, n - 4 bytes of JPEG (FFD8 .. FFD9), 16
bytes. The frames must fill the file exactly and their count must equal numFrames; any violation
raises SeqError.

vbb_to_mot (OC-199): every label and box id of the file is checked first (person -> conf 1 class 1; people,
person?, person-fa -> conf 0 class 8; anything else, or an id outside objLbl -> ValueError); vbb frame i -> frame i + 1,
frames 1..900 kept, rows (frame, id, x, y, w, h, conf, class, vis) with x, y, w, h = pos
(unclipped), id = the vbb id, vis = area(posv & pos) / area(pos) if occl = 1 and posv has
w, h > 0, else 1; sorted by (frame, id).

fetch: the member goes to <dest>/<name>.seq.partial (sha256 while writing), zipfile checks the
CRC at the end of the member, size and CRC must equal the members JSON, then the file is renamed
to <name>.seq. Any failure: FetchError and nothing left. An existing <name>.seq is reused after
its size, CRC32 (and recorded sha256, if given) are checked; a mismatch is a FetchError.

prepare_one: the .seq is parsed; a SeqError, a frame count different from the .vbb nFrame, fewer
than 900 frames, or a frame among 1..900 that OpenCV does not decode to 480x640x3 is a skip
(reason returned, nothing left). Frames 1..900 are JPEGs shift+1 .. shift+900 of the .seq
(shift 0 or 1; owner Ruling 2026-12-23 "D27 alignment: frame shift decided per recording set"),
written byte for byte to <out>/<name>/img1/%08d.jpg; with shift 1 fewer than 901 .seq frames is
a skip. gt/gt.txt (GT frame k = vbb index k - 1 for either shift) and seqinfo.ini (frameRate 30,
seqLength 900, 640x480) do not depend on the shift.

CLI `prepare --start S --n N --members JSON --anno-dir DIR --videos-dir DIR --out DIR --manifest
TXT --skips TXT --shift-sets {NN,NN,...|none} --shifts TXT [--seq-manifest SHA]`: the shift of
cNN_VNNN is 1 iff NN is in --shift-sets (two-digit set numbers; anything else: exit 2); first, before anything is fetched or written, every name
of the sample order from position S must be in the members JSON and its GT must convert (unknown
label, id outside objLbl, bad pos: exit 1 for the whole run); then it walks the order; per name:
.seq fetched to --videos-dir (FetchError: exit 1), prepare_one; built in <out>.partial with
<out>/keyframes.json ({name: [1..900]}) and moved on success; more than 10 skips or the order
exhausted: exit 1 with nothing left (fetched .seq files stay for reuse). On success the names
(sample order) go to --manifest, `<name> <shift>` lines (same order) to --shifts, and the skips (name TAB reason, header `# start=S n=N`) to
--skips. --out existing and not empty: exit 2. --seq-manifest: `<sha256>  <videos-dir>/<name>.seq`
lines, read for the recorded sha of a reused .seq and rewritten after every fetch.

CLI `verify --videos TXT --shifts TXT --data DIR --videos-dir DIR`: exit 0 only if the shifts
file lists the names of the videos list, in the same order, as `<name> <shift>` lines; each shift
is 1 iff the name's set is in SHIFT_SETS, else 0; and for every name <data>/<name>/img1 holds
exactly the files %08d.jpg for k = 1..900, each byte-identical to .seq frame k + shift of
<videos-dir>/<name>.seq. Otherwise `VERIFY FAIL: <reason>` on stderr and exit 1.

CLI `align --dets NPZ --gt GT`: sdb.motsynth.align_iou (imported unchanged), same output.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import re
import shutil
import struct
import sys
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import scipy.io

from sdb.motsynth import _file_sums, align_iou
from sdb.personpath import Stop, _atomic_write, _nonempty, gt_text, seqinfo

SEED = 20261223
N_FRAMES = 900
FPS = 30
WIDTH, HEIGHT = 640, 480
SKIP_LIMIT = 10
MIN_PERSON_BOXES = 900
MIN_PERSON_IDS = 2
USER_AGENT = "curl/8"
URL = "https://data.caltech.edu/api/records/f6rph-90m20/files/data_and_labels.zip/content"
# Recording sets whose frames are taken with a one-frame shift (img1 frame k = .seq frame k + 1):
# owner Ruling, research/LEDGER.md 2026-12-23 "D27 alignment: frame shift decided per recording set".
SHIFT_SETS = ("00", "01", "02", "06", "08")
LABELS = {"person": (1, 1), "people": (0, 8), "person?": (0, 8), "person-fa": (0, 8)}

SEQ_HEADER = 1024
SEQ_MAGIC = 0xFEED
SEQ_JPEG = 201
SEQ_TRAILER = 16
_SEQ_FIELDS = ("width", "height", "bitDepth", "bitDepthReal", "sizeBytes", "imageFormat",
               "numFrames", "pad", "trueImageSize")

_MEMBER_RE = re.compile(r"^(?:Train|Test)/set(\d{2})/set\1/(V\d{3})\.seq$")
_CONTENT_RANGE_RE = re.compile(r"^bytes 0-0/(\d+)$")


class FetchError(Exception):
    pass


class SeqError(Exception):
    pass


def seq_name(set_nn: str, video: str) -> str:
    return f"c{set_nn}_{video}"


def vbb_path(anno_dir: Path, name: str) -> Path:
    return anno_dir / f"set{name[1:3]}" / f"{name[4:]}.vbb"


# ---------------------------------------------------------------- HTTP ranges

class GetRangeFile(io.RawIOBase):
    """A read-only, seekable view of a remote file over HTTP GET byte ranges (no HEAD)."""

    def __init__(self, url: str, size: int | None = None, opener=urllib.request.urlopen,
                 timeout: float = 120):
        self.url, self.opener, self.timeout, self.pos = url, opener, timeout, 0
        if size is None:
            with self._get(0, 0) as r:
                cr = r.headers.get("Content-Range") or ""
                m = _CONTENT_RANGE_RE.match(cr.strip())
                if not m:
                    raise OSError(f"GET {url} bytes=0-0: Content-Range {cr!r}")
                if len(r.read(2)) != 1:
                    raise OSError(f"GET {url} bytes=0-0: not 1 byte")
            size = int(m.group(1))
        self.size = size

    def _get(self, a: int, z: int):
        req = urllib.request.Request(self.url, headers={"User-Agent": USER_AGENT,
                                                        "Range": f"bytes={a}-{z}"})
        r = self.opener(req, timeout=self.timeout)
        if r.status != 206:                     # never stream a 200 body
            r.__exit__(None, None, None)
            raise OSError(f"GET {self.url} bytes={a}-{z}: status {r.status}, not 206")
        return r

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            pos = off
        elif whence == io.SEEK_CUR:
            pos = self.pos + off
        elif whence == io.SEEK_END:
            pos = self.size + off
        else:
            raise ValueError(f"whence {whence}")
        if pos < 0:
            raise OSError(f"negative seek position {pos}")
        self.pos = pos
        return pos

    def readinto(self, b) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        a, z = self.pos, self.pos + n - 1
        with self._get(a, z) as r:
            data = r.read(n + 1)
        if len(data) != n:
            raise OSError(f"GET {self.url} bytes={a}-{z}: {len(data)} bytes, expected {n}")
        b[:n] = data
        self.pos += n
        return n


def _open_zip(url: str, opener, buffer_size: int, size: int | None = None):
    rf = GetRangeFile(url, size=size, opener=opener)
    return rf, zipfile.ZipFile(io.BufferedReader(rf, buffer_size=buffer_size))


def list_members(url: str = URL, opener=urllib.request.urlopen,
                 info: dict | None = None) -> dict[str, dict]:
    """{name: {member, size, crc}} over the archive's .seq members; with info, info gets
    {url, content_length}."""
    out: dict[str, dict] = {}
    rf, z = _open_zip(url, opener, 1 << 20)
    with z:
        for zi in z.infolist():
            m = _MEMBER_RE.match(zi.filename)
            if not m:
                continue
            name = seq_name(m.group(1), m.group(2))
            if name in out:
                raise ValueError(f"{name}: {out[name]['member']} and {zi.filename}")
            out[name] = {"member": zi.filename, "size": zi.file_size, "crc": zi.CRC}
    if info is not None:
        info.update(url=url, content_length=rf.size)
    return dict(sorted(out.items()))


def fetch(name: str, members: dict, dest_dir: Path, url: str = URL,
          opener=urllib.request.urlopen, sha: str | None = None,
          buffer_size: int = 8 << 20) -> tuple[Path, str]:
    """Returns (dest_dir/<name>.seq, sha256); see the module docstring."""
    m = members[name]
    dest_dir.mkdir(parents=True, exist_ok=True)
    final = dest_dir / f"{name}.seq"
    if final.exists():
        size, crc, got = _file_sums(final)
        if size != m["size"] or crc != m["crc"]:
            raise FetchError(f"{final}: size/crc {size}/{crc} != members {m['size']}/{m['crc']}")
        if sha is not None and got != sha:
            raise FetchError(f"{final}: sha256 {got} != recorded {sha}")
        return final, got
    part = dest_dir / f"{name}.seq.partial"
    try:
        _, z = _open_zip(url, opener, buffer_size)
        with z:
            zi = z.getinfo(m["member"])
            if zi.file_size != m["size"] or zi.CRC != m["crc"]:
                raise FetchError(f"{m['member']}: zip size/crc {zi.file_size}/{zi.CRC} != "
                                 f"members {m['size']}/{m['crc']}")
            h, n = hashlib.sha256(), 0
            with z.open(zi) as src, open(part, "wb") as f:
                while chunk := src.read(1 << 20):       # zipfile checks the CRC at the end
                    h.update(chunk)
                    f.write(chunk)
                    n += len(chunk)
        if n != m["size"]:
            raise FetchError(f"{m['member']}: {n} bytes, expected {m['size']}")
        got = h.hexdigest()
        if sha is not None and got != sha:
            raise FetchError(f"{m['member']}: sha256 {got} != recorded {sha}")
        os.replace(part, final)
    except FetchError:
        part.unlink(missing_ok=True)
        raise
    except Exception as e:
        part.unlink(missing_ok=True)
        raise FetchError(f"{name}: {type(e).__name__}: {e}") from e
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return final, got


# ---------------------------------------------------------------- vbb

def _as_list(x) -> list:
    """loadmat(squeeze_me=True) gives an empty array, a bare item or an array of items."""
    if isinstance(x, np.ndarray):
        return list(x.ravel())
    return [x]


def _posv4(v) -> tuple[float, ...]:
    a = np.asarray(v, dtype=np.float64).ravel()
    return tuple(float(t) for t in a) if a.size == 4 else (0.0, 0.0, 0.0, 0.0)


def _pos4(v, where: str) -> tuple[float, ...]:
    a = np.asarray(v, dtype=np.float64).ravel()
    if a.size != 4 or not np.all(np.isfinite(a)) or not a[2] * a[3] > 0:
        raise ValueError(f"{where}: bad pos {a.tolist()} (need 4 finite values, w * h > 0)")
    return tuple(float(t) for t in a)


def read_vbb(path: Path) -> tuple[int, list[list[dict]], list[str]]:
    A = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)["A"]
    n = int(A.nFrame)
    lists = _as_list(A.objLists)
    if len(lists) != n:
        raise ValueError(f"{path}: {len(lists)} objLists for nFrame {n}")
    frames = [[{"id": int(o.id), "pos": _pos4(o.pos, f"{path} vbb frame {i} id {o.id}"),
                "posv": _posv4(o.posv), "occl": int(o.occl)}
               for o in _as_list(objs)] for i, objs in enumerate(lists)]
    labels = [str(s) for s in _as_list(A.objLbl)]
    return n, frames, labels


def _label(labels: list[str], oid: int) -> str:
    if not 1 <= oid <= len(labels):
        raise ValueError(f"id {oid} outside objLbl (length {len(labels)})")
    return labels[oid - 1]


def _eligible_one(path: Path) -> bool:
    n, frames, labels = read_vbb(path)
    if n < N_FRAMES:
        return False
    try:
        ids = [o["id"] for objs in frames[:N_FRAMES] for o in objs
               if _label(labels, o["id"]) == "person"]
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None
    return len(ids) >= MIN_PERSON_BOXES and len(set(ids)) >= MIN_PERSON_IDS


def eligible(anno_dir: Path) -> list[str]:
    out = []
    for p in sorted(Path(anno_dir).glob("set[0-9][0-9]/V[0-9][0-9][0-9].vbb")):
        if _eligible_one(p):
            out.append(seq_name(p.parent.name[3:], p.stem))
    return sorted(out)


def sample_order(names, seed: int = SEED) -> list[str]:
    s = sorted(names)
    return random.Random(seed).sample(s, len(s))


# ---------------------------------------------------------------- GT

def _vis(pos, posv, occl: int) -> float:
    if occl != 1 or posv[2] <= 0 or posv[3] <= 0:
        return 1.0
    x1, y1 = max(pos[0], posv[0]), max(pos[1], posv[1])
    x2 = min(pos[0] + pos[2], posv[0] + posv[2])
    y2 = min(pos[1] + pos[3], posv[1] + posv[3])
    inter = max(x2 - x1, 0.0) * max(y2 - y1, 0.0)
    return inter / (pos[2] * pos[3])


def vbb_to_mot(path: Path, n_frames: int = N_FRAMES) -> list[tuple]:
    _, frames, labels = read_vbb(path)
    for k, lab in enumerate(labels):                 # every label of the file, before truncation
        if lab not in LABELS:
            raise ValueError(f"{path}: unknown label {lab!r} (id {k + 1})")
    try:
        for objs in frames:                          # every box id of the file, too
            for o in objs:
                _label(labels, o["id"])
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None
    rows = []
    for i, objs in enumerate(frames[:n_frames]):
        for o in objs:
            conf, cls = LABELS[labels[o["id"] - 1]]
            rows.append((i + 1, o["id"], *o["pos"], conf, cls, _vis(o["pos"], o["posv"], o["occl"])))
    return sorted(rows, key=lambda r: (r[0], r[1]))


# ---------------------------------------------------------------- seq

def parse_seq(data: bytes) -> tuple[dict, list[bytes]]:
    if len(data) < SEQ_HEADER:
        raise SeqError(f"{len(data)} bytes < header {SEQ_HEADER}")
    magic, = struct.unpack_from("<I", data, 0)
    if magic != SEQ_MAGIC:
        raise SeqError(f"magic {magic:#x} != {SEQ_MAGIC:#x}")
    hdr = dict(zip(_SEQ_FIELDS, struct.unpack_from("<9I", data, 548)))
    hdr["fps"], = struct.unpack_from("<d", data, 584)
    if hdr["imageFormat"] != SEQ_JPEG:
        raise SeqError(f"imageFormat {hdr['imageFormat']} != {SEQ_JPEG} (JPEG)")
    frames, pos, size = [], SEQ_HEADER, len(data)
    mv = memoryview(data)
    while pos < size:
        k = len(frames) + 1
        if pos + 4 > size:
            raise SeqError(f"frame {k}: {size - pos} bytes left, no length")
        n, = struct.unpack_from("<I", data, pos)
        if n < 8:
            raise SeqError(f"frame {k}: length {n}")
        a, z = pos + 4, pos + n                       # JPEG bytes [a, z)
        if z + SEQ_TRAILER > size:
            raise SeqError(f"frame {k}: JPEG + {SEQ_TRAILER}-byte trailer past the end")
        if mv[a:a + 2] != b"\xff\xd8" or mv[z - 2:z] != b"\xff\xd9":
            raise SeqError(f"frame {k}: not FFD8 .. FFD9")
        frames.append(bytes(mv[a:z]))
        pos = z + SEQ_TRAILER
    if len(frames) != hdr["numFrames"]:
        raise SeqError(f"{len(frames)} frames != header numFrames {hdr['numFrames']}")
    return hdr, frames


# ---------------------------------------------------------------- prepare

def _seq_reason(name: str, seq_path: Path, n_vbb: int, img_dir: Path,
                shift: int = 0) -> str | None:
    """Writes .seq frames shift+1 .. shift+900 to img_dir as 1..900; returns None or a skip
    reason."""
    try:
        _, frames = parse_seq(seq_path.read_bytes())
    except SeqError as e:
        return f"seq: {e}"
    if len(frames) != n_vbb:
        return f"seq {len(frames)} frames != vbb nFrame {n_vbb}"
    if len(frames) < N_FRAMES + shift:
        return f"seq {len(frames)} frames < {N_FRAMES + shift} (shift {shift})"
    for t, jpg in enumerate(frames[shift:shift + N_FRAMES], 1):
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.shape != (HEIGHT, WIDTH, 3):
            got = None if img is None else img.shape
            return f"frame {t}: decoded {got}, expected {(HEIGHT, WIDTH, 3)}"
        (img_dir / f"{t:08d}.jpg").write_bytes(jpg)
    return None


def prepare_one(name: str, seq_path: Path, anno_dir: Path, out: Path,
                shift: int = 0) -> str | None:
    """Writes out/<name>; returns None, or a skip reason (nothing left). An unknown label
    raises Stop; a shift other than 0 or 1 raises ValueError."""
    if shift not in (0, 1):
        raise ValueError(f"shift must be 0 or 1, got {shift!r}")
    vbb = vbb_path(anno_dir, name)
    try:
        rows = vbb_to_mot(vbb)
    except ValueError as e:
        raise Stop(f"{name}: {e}") from None
    n_vbb, _, _ = read_vbb(vbb)
    seq = out / name
    (seq / "img1").mkdir(parents=True)
    try:
        reason = _seq_reason(name, seq_path, n_vbb, seq / "img1", shift)
        if reason is not None:
            shutil.rmtree(seq)
            return reason
        (seq / "gt").mkdir()
        (seq / "gt" / "gt.txt").write_text(gt_text(rows))
        (seq / "seqinfo.ini").write_text(seqinfo(name, FPS, N_FRAMES, WIDTH, HEIGHT))
    except BaseException:
        shutil.rmtree(seq, ignore_errors=True)
        raise
    return None


def _read_sha_manifest(path: Path | None) -> dict[str, tuple[str, str]]:
    """{name: (sha, path text)} from `<sha>  <path>` lines."""
    out = {}
    if path is not None and path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                sha, p = line.split(None, 1)
                out[Path(p.strip()).stem] = (sha, p.strip())
    return out


def _write_sha_manifest(path: Path, shas: dict[str, tuple[str, str]]) -> None:
    _atomic_write(path, "".join(f"{s}  {p}\n" for s, p in shas.values()))


def _validated_order(a) -> tuple[dict, list[str]]:
    """(members, sample order from --start); every name's GT is converted and its member looked
    up before anything is fetched or written. Raises Stop."""
    members = json.loads(a.members.read_text())["members"]
    try:
        order = sample_order(eligible(a.anno_dir))[a.start:]
        for name in order:
            vbb_to_mot(vbb_path(a.anno_dir, name))
    except ValueError as e:
        raise Stop(str(e)) from None
    missing = [name for name in order if name not in members]
    if missing:
        raise Stop(f"not in {a.members}: {missing}")
    return members, order


def prepare(a, opener=urllib.request.urlopen) -> int:
    if _nonempty(a.out):
        print(f"{a.out} exists and is not empty", file=sys.stderr)
        return 2
    try:
        members, order = _validated_order(a)
    except Stop as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 1
    part = Path(str(a.out) + ".partial")
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    shas = _read_sha_manifest(a.seq_manifest)
    try:
        done, skips = [], []
        for name in order:
            if len(done) == a.n:
                break
            try:
                seq_path, sha = fetch(name, members, a.videos_dir, opener=opener,
                                      sha=shas.get(name, (None,))[0])
            except FetchError as e:
                raise Stop(f"fetch {name}: {e}") from None
            if a.seq_manifest is not None and shas.get(name, (None,))[0] != sha:
                shas[name] = (sha, str(a.videos_dir / f"{name}.seq"))
                _write_sha_manifest(a.seq_manifest, shas)
            shift = _shift(name, a.shift_sets)
            reason = prepare_one(name, seq_path, a.anno_dir, part, shift=shift)
            if reason is None:
                done.append(name)
                print(f"ok {name} seq_bytes={seq_path.stat().st_size} sha256={sha} "
                      f"frames={N_FRAMES} shift={shift}", flush=True)
            else:
                skips.append((name, reason))
                print(f"skip {name}\t{reason}", file=sys.stderr, flush=True)
                if len(skips) > SKIP_LIMIT:
                    raise Stop(f"skip limit: {len(skips)} skips > {SKIP_LIMIT}")
        if len(done) < a.n:
            raise Stop(f"not enough videos: {len(done)} < {a.n}")
        keyf = {name: list(range(1, N_FRAMES + 1)) for name in sorted(done)}
        (part / "keyframes.json").write_text(json.dumps(keyf, sort_keys=True) + "\n")
    except Stop as e:
        print(f"STOP: {e}", file=sys.stderr)
        shutil.rmtree(part, ignore_errors=True)
        return 1
    except BaseException:
        shutil.rmtree(part, ignore_errors=True)
        raise
    if a.out.exists():
        a.out.rmdir()                                       # empty (checked above)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    os.replace(part, a.out)
    _atomic_write(a.skips, f"# start={a.start} n={a.n}\n" + "".join(f"{u}\t{r}\n" for u, r in skips))
    _atomic_write(a.manifest, "".join(u + "\n" for u in done))
    _atomic_write(a.shifts, "".join(f"{u} {_shift(u, a.shift_sets)}\n" for u in done))
    print(f"prepared {len(done)} videos, {len(skips)} skips", flush=True)
    return 0


# ---------------------------------------------------------------- verify

def _lines(path: Path) -> list[str]:
    return [x.strip() for x in Path(path).read_text().splitlines() if x.strip()]


def verify(videos: Path, shifts: Path, data: Path, videos_dir: Path) -> str | None:
    """None if the prepared tree matches SHIFT_SETS and the .seq files, else the failure reason."""
    try:
        names, shift_lines = _lines(videos), _lines(shifts)
    except OSError as e:
        return f"{type(e).__name__}: {e}"
    pairs = []
    for line in shift_lines:
        w = line.split()
        if len(w) != 2 or w[1] not in ("0", "1"):
            return f"{shifts}: bad line {line!r} (want `<name> <0|1>`)"
        pairs.append((w[0], int(w[1])))
    if [n for n, _ in pairs] != names:
        return f"{shifts}: names {[n for n, _ in pairs]} != {videos} names {names} (same order)"
    want_files = {f"{k:08d}.jpg" for k in range(1, N_FRAMES + 1)}
    for name, shift in pairs:
        want = 1 if name[1:3] in SHIFT_SETS else 0
        if shift != want:
            return f"{name}: shift {shift} in {shifts}, SHIFT_SETS {SHIFT_SETS} say {want}"
        img = Path(data) / name / "img1"
        got_files = {p.name for p in img.iterdir()} if img.is_dir() else set()
        if got_files != want_files:
            extra, missing = sorted(got_files - want_files), sorted(want_files - got_files)
            return f"{img}: extra files {extra[:5]}, missing {missing[:5]} (want 00000001..00000900.jpg)"
        try:
            _, frames = parse_seq((Path(videos_dir) / f"{name}.seq").read_bytes())
        except (OSError, SeqError) as e:
            return f"{name}: seq: {e}"
        if len(frames) < N_FRAMES + shift:
            return f"{name}: seq {len(frames)} frames < {N_FRAMES + shift}"
        for k in range(1, N_FRAMES + 1):
            if (img / f"{k:08d}.jpg").read_bytes() != frames[k - 1 + shift]:
                return f"{name}: img1 frame {k} != .seq frame {k + shift} (shift {shift})"
    return None


# ---------------------------------------------------------------- CLI

def _shift(name: str, shift_sets: frozenset[str]) -> int:
    return 1 if name[1:3] in shift_sets else 0


def _shift_sets(v: str) -> frozenset[str]:
    """`none`, or a comma-separated list of two-digit set numbers."""
    if v == "none":
        return frozenset()
    if not re.fullmatch(r"\d{2}(,\d{2})*", v):
        raise argparse.ArgumentTypeError(f"expected `none` or two-digit sets like 00,01; got {v!r}")
    return frozenset(v.split(","))


def _positive(v: str) -> int:
    n = int(v)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {n}")
    return n


def main(argv=None, opener=urllib.request.urlopen) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("eligible")
    p.add_argument("--anno-dir", type=Path, required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--n", type=_positive, required=True)
    for opt in ("--members", "--anno-dir", "--videos-dir", "--out", "--manifest", "--skips",
                "--shifts"):
        p.add_argument(opt, type=Path, required=True)
    p.add_argument("--shift-sets", type=_shift_sets, required=True)
    p.add_argument("--seq-manifest", type=Path, default=None)
    p = sub.add_parser("verify")
    for opt in ("--videos", "--shifts", "--data", "--videos-dir"):
        p.add_argument(opt, type=Path, required=True)
    p = sub.add_parser("align")
    p.add_argument("--dets", type=Path, required=True)
    p.add_argument("--gt", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "list":
        info: dict = {}
        members = list_members(URL, opener=opener, info=info)
        _atomic_write(a.out, json.dumps({**info, "members": members}, indent=1,
                                        sort_keys=True) + "\n")
        print(f"{len(members)} members -> {a.out}")
        return 0
    if a.cmd == "eligible":
        try:
            names = eligible(a.anno_dir)
        except ValueError as e:
            print(f"STOP: {e}", file=sys.stderr)
            return 1
        print(len(names))
        for name in names:
            print(name)
        return 0
    if a.cmd == "verify":
        reason = verify(a.videos, a.shifts, a.data, a.videos_dir)
        if reason is not None:
            print(f"VERIFY FAIL: {reason}", file=sys.stderr)
            return 1
        print(f"verify ok: {len(_lines(a.videos))} videos")
        return 0
    if a.cmd == "prepare":
        if a.start < 0:
            ap.error("--start must be >= 0")
        return prepare(a, opener=opener)
    res = align_iou(a.dets, a.gt)
    for o, v in res.items():
        print(f"offset={o} mean_iou={v:.6f}")
    best = max(res, key=lambda o: (res[o], o == 0))
    print(f"best={best}")
    return 0 if best == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
