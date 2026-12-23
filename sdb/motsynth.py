"""D26: MOTSynth preparation (archive listing, HTTP range fetch, frames, MOT GT, alignment).

Sources: the three video archives MOTSynth_{1,2,3}.zip on motchallenge.net (members
`MOTSynth_k/<NNN>.mp4`), read over HTTP byte ranges (RangeFile: HEAD for the size, then
`Range: bytes=a-b` GETs; User-Agent `curl/8`, nothing else identifying; a non-206 answer or a
short read raises OSError), and MOTSynth_mot_annotations.zip on disk
(`mot_annotations/<NNN>/gt/gt.txt`: frame, id (0-based), x, y, w, h, flag, class, visibility,
3 world coordinates).

CLI `list --out JSON`: reads the archives' central directories and writes
{"archives": {name: {url, content_length, last_modified}}, "members": {NNN: {archive, member,
size, crc}}} (an id in two archives: error).

eligible: ids in both the members JSON and the annotation zip, sorted.
sample_order: random.Random(20261218).sample(sorted(ids), len).

fetch: the member goes to <dest>/<NNN>.mp4.partial (sha256 computed while writing), zipfile
checks its CRC at the end of the member, the size and CRC must equal the members JSON, then the
file is renamed to <NNN>.mp4. Any failure (HTTP, short read, CRC): FetchError and no .partial and
no .mp4 left. An existing <NNN>.mp4 is reused after its size, CRC32 (and the recorded sha256, if
one is given) are checked; a mismatch is a FetchError.

convert_gt: every row of the file is checked first: (flag 1, class 1) -> conf 1 class 1,
(flag 0, class 8) -> conf 0 class 8, anything else or an id twice in one frame -> ValueError;
then rows with frame <= 900 are kept as (frame, id + 1, x, y, w, h, conf, class, vis), sorted by
(frame, id); boxes unclipped; world coordinates dropped. gt_ok_span: the (untruncated) GT has a
row on frame 1 and its last frame is >= 900.

CLI `prepare --start S --n N --members JSON --anno-zip ZIP --videos-dir DIR --out DIR
--manifest TXT --skips TXT [--mp4-manifest SHA]`: walks the sample order from position S; per id:
GT checked (bad label / repeated id: exit 1 for the whole run; span not ok: skip, no fetch),
mp4 fetched to --videos-dir (FetchError: exit 1 for the whole run, not a skip), first 900
frames decoded with cv2.VideoCapture and written ms<NNN>/img1/%08d.jpg (JPEG quality 95),
decoded again and compared by per-frame sha256 (mismatch: exit 1); fewer than 900 frames: skip;
frames of more than one size: exit 1. seqinfo.ini: name ms<NNN>, frameRate 20, seqLength 900,
imWidth/imHeight of the decoded frames. Writes <out>/ms<NNN>/{img1, gt/gt.txt, seqinfo.ini} and
<out>/keyframes.json ({ms<NNN>: [1..900]}), built in <out>.partial and moved on success; more
than 10 skips or the order exhausted: exit 1 with nothing left (no out dir, manifest or skips;
fetched mp4s stay in --videos-dir for reuse). On success the names (sample order) go to
--manifest and the skips (name TAB reason, header `# start=S n=N`) to --skips. --out existing
and not empty: exit 2. --mp4-manifest: `<sha256>  <videos-dir>/<NNN>.mp4` lines, read for the
recorded sha of a reused mp4 and rewritten (atomically) after every fetch, success or not.

align_iou / CLI `align --dets NPZ --gt GT`: for offsets -2..2, the mean over class-1 GT boxes of
the best IoU with the cached detections (sdb.detect npz, x1 y1 x2 y2, 1-based frames, loaded as
run_schedules does) of frame t + offset with score >= 0.6 (0 if none); only frames t with
t + o in 1..n_frames for every offset are counted, so all offsets share one denominator.
Prints `offset=<o> mean_iou=<v>` per offset and `best=<o>`; exit 0 if best is 0, else 1.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import sys
import urllib.request
import zipfile
import zlib
from pathlib import Path

import cv2
import numpy as np

from sdb.personpath import Stop, _atomic_write, _nonempty, gt_text, seqinfo
from sdb.personpath import sample_order as _sample_order

SEED = 20261218
N_FRAMES = 900
FPS = 20
SKIP_LIMIT = 10
JPEG_QUALITY = 95
USER_AGENT = "curl/8"
BASE_URL = "https://motchallenge.net/data/"
ARCHIVES = {f"MOTSynth_{k}.zip": f"{BASE_URL}MOTSynth_{k}.zip" for k in (1, 2, 3)}
CLASSES = {(1, 1): (1, 1), (0, 8): (0, 8)}          # (flag, class) -> (conf, class)
OFFSETS = range(-2, 3)

_MEMBER_RE = re.compile(r"^MOTSynth_\d+/(\d+)\.mp4$")
_GT_RE = re.compile(r"^mot_annotations/(\d+)/gt/gt\.txt$")


class FetchError(Exception):
    pass


def seq_name(nnn: str) -> str:
    return f"ms{nnn}"


# ---------------------------------------------------------------- HTTP ranges

class RangeFile(io.RawIOBase):
    """A read-only, seekable view of a remote file over HTTP byte ranges."""

    def __init__(self, url: str, opener=urllib.request.urlopen, timeout: float = 120):
        self.url, self.opener, self.timeout, self.pos = url, opener, timeout, 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with opener(req, timeout=timeout) as r:
            if r.status != 200:
                raise OSError(f"HEAD {url}: status {r.status}")
            self.headers = dict(r.headers)
        self.size = int(self.headers["Content-Length"])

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
        req = urllib.request.Request(self.url, headers={"User-Agent": USER_AGENT,
                                                        "Range": f"bytes={a}-{z}"})
        with self.opener(req, timeout=self.timeout) as r:
            if r.status != 206:
                raise OSError(f"GET {self.url} bytes={a}-{z}: status {r.status}, not 206")
            data = r.read()
        if len(data) != n:
            raise OSError(f"GET {self.url} bytes={a}-{z}: {len(data)} bytes, expected {n}")
        b[:n] = data
        self.pos += n
        return n


def _open_zip(url: str, opener, buffer_size: int) -> tuple[RangeFile, zipfile.ZipFile]:
    rf = RangeFile(url, opener=opener)
    return rf, zipfile.ZipFile(io.BufferedReader(rf, buffer_size=buffer_size))


def list_members(archives: dict[str, str], opener=urllib.request.urlopen,
                 info: dict | None = None) -> dict[str, dict]:
    """{NNN: {archive, member, size, crc}} over the archives' central directories; with info,
    info[name] = {url, content_length, last_modified} is filled for each archive."""
    out: dict[str, dict] = {}
    for name, url in archives.items():
        rf, z = _open_zip(url, opener, 1 << 20)
        with z:
            for zi in z.infolist():
                m = _MEMBER_RE.match(zi.filename)
                if not m:
                    continue
                nnn = m.group(1)
                if nnn in out:
                    raise ValueError(f"id {nnn} in {out[nnn]['archive']} and {name}")
                out[nnn] = {"archive": name, "member": zi.filename, "size": zi.file_size,
                            "crc": zi.CRC}
        if info is not None:
            info[name] = {"url": url, "content_length": rf.size,
                          "last_modified": rf.headers.get("Last-Modified")}
    return dict(sorted(out.items()))


def _file_sums(path: Path) -> tuple[int, int, str]:
    h, crc, size = hashlib.sha256(), 0, 0
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
            crc = zlib.crc32(chunk, crc)
            size += len(chunk)
    return size, crc, h.hexdigest()


def fetch(nnn: str, members: dict, dest_dir: Path, opener=urllib.request.urlopen,
          sha: str | None = None, archives: dict[str, str] = ARCHIVES,
          buffer_size: int = 8 << 20) -> tuple[Path, str]:
    """Returns (dest_dir/<NNN>.mp4, sha256); see the module docstring."""
    m = members[nnn]
    dest_dir.mkdir(parents=True, exist_ok=True)
    final = dest_dir / f"{nnn}.mp4"
    if final.exists():
        size, crc, got = _file_sums(final)
        if size != m["size"] or crc != m["crc"]:
            raise FetchError(f"{final}: size/crc {size}/{crc} != members {m['size']}/{m['crc']}")
        if sha is not None and got != sha:
            raise FetchError(f"{final}: sha256 {got} != recorded {sha}")
        return final, got
    part = dest_dir / f"{nnn}.mp4.partial"
    try:
        _, z = _open_zip(archives[m["archive"]], opener, buffer_size)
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
        raise FetchError(f"{nnn}: {type(e).__name__}: {e}") from e
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return final, got


# ---------------------------------------------------------------- ids

def _gt_members(anno_zip: Path) -> dict[str, str]:
    with zipfile.ZipFile(anno_zip) as z:
        return {m.group(1): n for n in z.namelist() if (m := _GT_RE.match(n))}


def eligible(members: dict, anno_zip: Path) -> list[str]:
    return sorted(set(members) & set(_gt_members(anno_zip)))


def sample_order(ids, seed: int = SEED) -> list[str]:
    return _sample_order(ids, seed)


# ---------------------------------------------------------------- GT

def parse_gt(text: str) -> list[tuple]:
    """Raw rows (frame, id, x, y, w, h, flag, class, vis) of a MOTSynth gt.txt."""
    rows = []
    for ln, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        f = line.split(",")
        if len(f) < 9:
            raise ValueError(f"line {ln}: {len(f)} columns")
        rows.append((int(f[0]), int(f[1]), float(f[2]), float(f[3]), float(f[4]), float(f[5]),
                     int(f[6]), int(f[7]), float(f[8])))
    return rows


def convert_gt(text: str, n_frames: int = N_FRAMES) -> list[tuple]:
    raw = parse_gt(text)
    seen = set()
    for r in raw:                                    # the whole file, before truncation
        if (r[6], r[7]) not in CLASSES:
            raise ValueError(f"unknown (flag, class) {(r[6], r[7])} on frame {r[0]}")
        if (r[0], r[1]) in seen:
            raise ValueError(f"repeated id {r[1]} in frame {r[0]}")
        seen.add((r[0], r[1]))
    rows = [(t, i + 1, x, y, w, h, *CLASSES[(fl, c)], v)
            for t, i, x, y, w, h, fl, c, v in raw if t <= n_frames]
    return sorted(rows, key=lambda r: (r[0], r[1]))


def gt_ok_span(rows) -> bool:
    frames = [r[0] for r in rows]
    return bool(frames) and min(frames) == 1 and max(frames) >= N_FRAMES


def _span_reason(raw) -> str | None:
    if gt_ok_span(raw):
        return None
    if not raw:
        return "GT empty"
    return f"GT frames {min(r[0] for r in raw)}..{max(r[0] for r in raw)} (need 1 and >= {N_FRAMES})"


def read_gt(nnn: str, anno_zip: Path) -> str:
    with zipfile.ZipFile(anno_zip) as z:
        return z.read(f"mot_annotations/{nnn}/gt/gt.txt").decode()


def check_gt(nnn: str, anno_zip: Path) -> tuple[list[tuple], str | None]:
    """(converted rows, skip reason or None); a bad label or repeated id raises Stop."""
    text = read_gt(nnn, anno_zip)
    try:
        rows = convert_gt(text)
    except ValueError as e:
        raise Stop(f"{nnn}: {e}") from None
    return rows, _span_reason(parse_gt(text))


# ---------------------------------------------------------------- frames

def decode_first(path: Path, n: int, write_dir: Path | None = None) -> tuple[list[str], set]:
    """Per-frame sha256 of the first n decoded frames (fewer if read() fails earlier) and the
    set of their shapes; with write_dir, frame t goes to write_dir/%08d.jpg (quality 95)."""
    cap = cv2.VideoCapture(str(path))
    hashes, shapes = [], set()
    try:
        while len(hashes) < n:
            ok, img = cap.read()
            if not ok or img is None:
                break
            shapes.add(img.shape)
            hashes.append(hashlib.sha256(img.tobytes()).hexdigest())
            if write_dir is not None:
                dst = write_dir / f"{len(hashes):08d}.jpg"
                if not cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
                    raise Stop(f"imwrite failed: {dst}")
    finally:
        cap.release()
    return hashes, shapes


def prepare_one(nnn: str, mp4: Path, anno_zip: Path, out: Path) -> str | None:
    """Writes out/ms<NNN>; returns None, or a skip reason (nothing left). Raises Stop."""
    rows, reason = check_gt(nnn, anno_zip)
    if reason is not None:
        return reason
    name = seq_name(nnn)
    seq = out / name
    (seq / "img1").mkdir(parents=True)
    try:
        hashes, shapes = decode_first(mp4, N_FRAMES, seq / "img1")
        if len(hashes) < N_FRAMES:
            shutil.rmtree(seq)
            return f"decoded {len(hashes)} frames < {N_FRAMES}"
        sizes = {sh[:2] for sh in shapes}
        if len(sizes) != 1:
            raise Stop(f"{nnn}: decoded frame sizes (h, w) {sorted(sizes)}")
        hashes_b, _ = decode_first(mp4, N_FRAMES, None)
        if hashes_b != hashes:
            raise Stop(f"{nnn}: pass B decode differs from pass A")
    except BaseException:
        shutil.rmtree(seq, ignore_errors=True)
        raise
    (H, W), = sizes
    (seq / "gt").mkdir()
    (seq / "gt" / "gt.txt").write_text(gt_text(rows))
    (seq / "seqinfo.ini").write_text(seqinfo(name, FPS, N_FRAMES, W, H))
    return None


# ---------------------------------------------------------------- prepare

def _read_sha_manifest(path: Path | None) -> dict[str, tuple[str, str]]:
    """{NNN: (sha, path text)} from `<sha>  <path>` lines."""
    out = {}
    if path is not None and path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                sha, p = line.split(None, 1)
                out[Path(p.strip()).stem] = (sha, p.strip())
    return out


def _write_sha_manifest(path: Path, shas: dict[str, tuple[str, str]]) -> None:
    _atomic_write(path, "".join(f"{s}  {p}\n" for s, p in shas.values()))


def prepare(a, opener=urllib.request.urlopen) -> int:
    if _nonempty(a.out):
        print(f"{a.out} exists and is not empty", file=sys.stderr)
        return 2
    part = Path(str(a.out) + ".partial")
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    shas = _read_sha_manifest(a.mp4_manifest)
    try:
        members = json.loads(a.members.read_text())["members"]
        order = sample_order(eligible(members, a.anno_zip))
        done, skips = [], []
        for nnn in order[a.start:]:
            if len(done) == a.n:
                break
            name = seq_name(nnn)
            _, reason = check_gt(nnn, a.anno_zip)          # before any download
            if reason is None:
                try:
                    mp4, sha = fetch(nnn, members, a.videos_dir, opener=opener,
                                     sha=shas.get(nnn, (None,))[0])
                except FetchError as e:
                    raise Stop(f"fetch {nnn}: {e}") from None
                if a.mp4_manifest is not None and shas.get(nnn, (None,))[0] != sha:
                    shas[nnn] = (sha, str(a.videos_dir / f"{nnn}.mp4"))
                    _write_sha_manifest(a.mp4_manifest, shas)
                reason = prepare_one(nnn, mp4, a.anno_zip, part)
            if reason is None:
                done.append(name)
                print(f"ok {name} mp4_bytes={mp4.stat().st_size} sha256={sha} "
                      f"decoded={N_FRAMES} (twice)", flush=True)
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
    print(f"prepared {len(done)} videos, {len(skips)} skips", flush=True)
    return 0


# ---------------------------------------------------------------- alignment

def _iou(box, cands) -> float:
    if len(cands) == 0:
        return 0.0
    x1 = np.maximum(box[0], cands[:, 0])
    y1 = np.maximum(box[1], cands[:, 1])
    x2 = np.minimum(box[2], cands[:, 2])
    y2 = np.minimum(box[3], cands[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (box[2] - box[0]) * (box[3] - box[1])
    b = (cands[:, 2] - cands[:, 0]) * (cands[:, 3] - cands[:, 1])
    return float(np.max(inter / np.maximum(a + b - inter, 1e-12)))


def align_iou(dets_npz: Path, gt_txt: Path, score: float = 0.6,
              offsets=OFFSETS) -> dict[int, float]:
    dets = dict(np.load(dets_npz))                          # as run_schedules loads a cache
    n = int(dets["n_frames"])
    keep = dets["scores"] >= score                          # as track.py applies --det-score
    by_frame = {int(f): dets["boxes"][keep & (dets["frame"] == f)].astype(np.float64)
                for f in np.unique(dets["frame"][keep])}
    empty = np.zeros((0, 4))
    offsets = list(offsets)
    lo, hi = 1 - min(offsets), n - max(offsets)
    gt = []
    for line in Path(gt_txt).read_text().splitlines():
        f = line.split(",")
        if len(f) >= 8 and int(f[7]) == 1 and lo <= int(f[0]) <= hi:
            x, y, w, h = (float(v) for v in f[2:6])
            gt.append((int(f[0]), np.array([x, y, x + w, y + h])))
    if not gt:
        raise ValueError(f"{gt_txt}: no class-1 GT box on frames {lo}..{hi}")
    return {o: float(np.mean([_iou(b, by_frame.get(t + o, empty)) for t, b in gt]))
            for o in offsets}


# ---------------------------------------------------------------- CLI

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
    p = sub.add_parser("prepare")
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--n", type=_positive, required=True)
    for opt in ("--members", "--anno-zip", "--videos-dir", "--out", "--manifest", "--skips"):
        p.add_argument(opt, type=Path, required=True)
    p.add_argument("--mp4-manifest", type=Path, default=None)
    p = sub.add_parser("align")
    p.add_argument("--dets", type=Path, required=True)
    p.add_argument("--gt", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "list":
        info: dict = {}
        members = list_members(ARCHIVES, opener=opener, info=info)
        _atomic_write(a.out, json.dumps({"archives": info, "members": members}, indent=1,
                                        sort_keys=True) + "\n")
        print(f"{len(members)} members in {len(info)} archives -> {a.out}")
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
