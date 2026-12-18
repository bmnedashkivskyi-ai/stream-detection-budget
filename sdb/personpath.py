"""D24: PersonPath22 preparation (eligibility, sample order, frames, MOT GT, key frames).

Inputs: anno_amodal.zip (one JSON per video, member `.../<uid>.mp4.json`, top-level
{entities, metadata}) and videos.zip (member `.../<uid>.mp4`). A uid is the file name
without `.mp4`, e.g. `uid_vid_00231`.

eligible: uids with both an amodal JSON and a video, and round(metadata.fps) in
{24, 25, 29, 30}; sorted. sample_order: random.Random(20261209).sample(sorted(uids), len).

convert_gt: per entity one MOT row (frame_idx + 1, id + 1, bb as x, y, w, h unclipped,
conf 1, class, vis 1), sorted by (frame, id). Class by precedence over the label keys:
reflection -> 12, else crowd -> 8, else person_in_vehicle or person_on_open_vehicle -> 2,
else 1. The labels of ALL entities are checked first: no `labels`, an empty labels dict, a
key outside LABELS or a value other than 1/True raises UnknownLabel; only then an id twice
in one frame raises RepeatedId. Box values are written with 3 decimals.

CLI `bbcheck --uids U...`: prints one JSON line per uid (box count, fraction of [x, y, w, h]
boxes inside the frame, fraction with w, h > 0, fraction with bb[2] < bb[0] and
bb[3] < bb[1] (impossible under an x1, y1, x2, y2 reading), time vs frame_idx / fps * 1000 error in ms,
...). Refuses (exit 2, nothing printed) any uid that is not eligible or whose sample-order
position is < SAMPLE_REACH (50): the 40-video sample is drawn from those positions.

CLI `prepare --n N`: walks the sample order from position --start (default 0). Per uid:
labels checked (as in convert_gt; a bad one: exit 1 for the whole run), repeated id in a frame -> skip,
frame_idx outside [0, number_of_frames) or data_path != <uid>.mp4 -> exit 1; the video
member is extracted to a temp file under --scratch (deleted after), decoded by
cv2.VideoCapture until read() fails (pass A writes img1/%08d.jpg, JPEG quality 95, frame
t = decoded index + 1); decoded count != int(number_of_frames) -> skip; the size of any
decoded frame != metadata resolution -> exit 1; pass B decodes again and compares per-frame sha256 of the
decoded arrays in memory (mismatch: exit 1); no key frame (no entity at all) -> exit 1.
Writes <out>/<uid>/{img1, gt/gt.txt, seqinfo.ini (seqLength N)},
<kf-out>/<uid>/{gt/gt.txt, seqinfo.ini} with the key frames (frames with >= 1 entity)
renumbered 1..K (seqLength K), and <out>/keyframes.json ({uid: [frames]}, sorted keys).
Skips (uid TAB reason) go to stderr as they happen. More than SKIP_LIMIT (10) skips, or the
order exhausted before N videos pass: exit 1. Everything is built in <out>.partial and
<kf-out>.partial and moved into place only on success; on any exit 1 nothing is left
(no out dirs, manifest or skips file). On success the N uids (sample order, exactly one per line)
go to --manifest and the skips to --skips (header line `# start=P n=N`), each written
atomically. --n must be >= 1. An --out or --kf-out
that exists and is not empty: exit 2.

D25 options (each needs an explicit --skips; usage error otherwise).
--stop P: the walk covers positions start..P-1 only (P > start); --allow-fewer
(only with --stop): fewer than N passing videos is success (at least one must pass) and
the manifest lists those that passed; the skips header gains ` stop=P`. --visible-zip Z
and --kfv-out D (both or neither): Z (anno_visible.zip, same layout as the amodal zip) must
hold a JSON for every walked uid (else exit 1) with metadata.data_path <uid>.mp4 and every
frame_idx in [0, number_of_frames) (else exit 1; checked after the skip rules, as amodal).
Its entities go through convert_gt: the labels of both files are checked before any
repeated-id skip; a visible repeated id skips the video (`visible repeated id (...)`). visible_kf_rows keeps the visible rows
on the AMODAL key frames, renumbered with the amodal key-frame list; the rest are dropped
and counted. Writes D/<uid>/{gt/gt.txt, seqinfo.ini (seqLength K, as in the kf tree)} and
D/dropped.json ({uid: dropped}, sorted keys), built in D.partial like the others; D
existing and not empty: exit 2. Without these options every output is as before.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2

SEED = 20261209
FPS_OK = {24, 25, 29, 30}
SKIP_LIMIT = 10
SAMPLE_REACH = 50          # positions 0..49 may enter the sample (40 + at most 10 skips)
JPEG_QUALITY = 95
LABELS = frozenset({"person", "fully_occluded", "sitting_person", "person_in_background",
                    "standing_person", "severly_occluded_person", "crowd",
                    "person_on_open_vehicle", "reflection", "person_in_vehicle"})

RAW = Path("data/raw/personpath22")
_ANNO_RE = re.compile(r"(?:^|/)([^/]+)\.mp4\.json$")
_VIDEO_RE = re.compile(r"(?:^|/)([^/]+)\.mp4$")


class UnknownLabel(Exception):
    pass


class RepeatedId(Exception):
    pass


class Stop(Exception):
    """Stops the whole preparation run (exit 1, no output)."""


# ---------------------------------------------------------------- zips

def _members(zip_path: Path, rx: re.Pattern) -> dict[str, str]:
    out: dict[str, str] = {}
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            m = rx.search(name)
            if m:
                if m.group(1) in out:
                    raise Stop(f"{zip_path}: two members for {m.group(1)}")
                out[m.group(1)] = name
    return out


def load_anno(anno_zip: Path, uid: str) -> dict:
    with zipfile.ZipFile(anno_zip) as z:
        return json.loads(z.read(_members(anno_zip, _ANNO_RE)[uid]))


def eligible(anno_zip: Path, videos_zip: Path) -> list[str]:
    annos = _members(anno_zip, _ANNO_RE)
    videos = _members(videos_zip, _VIDEO_RE)
    out = []
    with zipfile.ZipFile(anno_zip) as z:
        for uid in sorted(set(annos) & set(videos)):
            fps = json.loads(z.read(annos[uid]))["metadata"]["fps"]
            if round(float(fps)) in FPS_OK:
                out.append(uid)
    return out


def sample_order(uids, seed: int = SEED) -> list[str]:
    s = sorted(uids)
    return random.Random(seed).sample(s, len(s))


# ---------------------------------------------------------------- GT

def _label_value_ok(v) -> bool:
    return v is True or (type(v) is int and v == 1)


def entity_class(labels: dict) -> int:
    if not isinstance(labels, dict) or not labels:
        raise UnknownLabel(f"missing or empty labels: {labels!r}")
    keys = set(labels)
    unknown = keys - LABELS
    if unknown:
        raise UnknownLabel(f"unknown label keys {sorted(unknown)}")
    bad = {k: v for k, v in labels.items() if not _label_value_ok(v)}
    if bad:
        raise UnknownLabel(f"label values other than 1/True: {bad}")
    if "reflection" in keys:
        return 12
    if "crowd" in keys:
        return 8
    if keys & {"person_in_vehicle", "person_on_open_vehicle"}:
        return 2
    return 1


def convert_gt(entities) -> list[tuple]:
    classes = [entity_class(e.get("labels")) for e in entities]    # all labels first
    rows, seen = [], set()
    for e, cls in zip(entities, classes):
        t, i = int(e["blob"]["frame_idx"]) + 1, int(e["id"]) + 1
        if (t, i) in seen:
            raise RepeatedId(f"repeated id {i - 1} in frame_idx {t - 1}")
        seen.add((t, i))
        x, y, w, h = (float(v) for v in e["bb"])
        rows.append((t, i, x, y, w, h, 1, cls, 1))
    return sorted(rows, key=lambda r: (r[0], r[1]))


def gt_text(rows) -> str:
    return "".join(f"{t},{i},{x:.3f},{y:.3f},{w:.3f},{h:.3f},{c},{k},{v}\n"
                   for t, i, x, y, w, h, c, k, v in rows)


def key_frames(rows) -> list[int]:
    return sorted({r[0] for r in rows})


def renumber(rows, kf: list[int]) -> list[tuple]:
    new = {t: j + 1 for j, t in enumerate(kf)}
    return [(new[r[0]], *r[1:]) for r in rows if r[0] in new]


def visible_kf_rows(vis_entities, kf: list[int]) -> tuple[list[tuple], int]:
    """Visible entities (convert_gt: UnknownLabel / RepeatedId propagate) kept on the amodal
    key frames kf and renumbered 1..K with that list; returns (rows, number dropped)."""
    rows = convert_gt(vis_entities)
    kept = renumber(rows, kf)
    return kept, len(rows) - len(kept)


def seqinfo(name: str, fps, n: int, width: int, height: int) -> str:
    return (f"[Sequence]\nname={name}\nimDir=img1\nframeRate={fps}\nseqLength={n}\n"
            f"imWidth={width}\nimHeight={height}\nimExt=.jpg\n")


# ---------------------------------------------------------------- bbcheck

def bbcheck_anno(anno: dict) -> dict:
    md = anno["metadata"]
    W, H, fps = md["resolution"]["width"], md["resolution"]["height"], float(md["fps"])
    ents = anno["entities"]
    n = len(ents)
    inside = pos = xyxy_neg = 0
    errs = []
    for e in ents:
        x, y, w, h = (float(v) for v in e["bb"])
        inside += x >= 0 and y >= 0 and x + w <= W and y + h <= H
        pos += w > 0 and h > 0
        xyxy_neg += w < x and h < y           # read as x1, y1, x2, y2: x2 < x1 and y2 < y1
        errs.append(abs(float(e["time"]) - int(e["blob"]["frame_idx"]) / fps * 1000.0))
    errs.sort()
    return {"n_boxes": n, "width": W, "height": H, "fps": fps,
            "number_of_frames": int(md["number_of_frames"]),
            "max_frame_idx": max((int(e["blob"]["frame_idx"]) for e in ents), default=None),
            "frac_inside_xywh": inside / n if n else None,
            "frac_positive_wh": pos / n if n else None,
            "frac_x2_lt_x1_and_y2_lt_y1": xyxy_neg / n if n else None,
            "max_time_err_ms": errs[-1] if errs else None,
            "median_time_err_ms": errs[len(errs) // 2] if errs else None}


def bbcheck(uid: str, anno_zip: Path = RAW / "anno_amodal.zip") -> dict:
    return {"uid": uid, **bbcheck_anno(load_anno(anno_zip, uid))}


# ---------------------------------------------------------------- frames

def decode(path: Path, write_dir: Path | None = None) -> tuple[list[str], set]:
    """Per-frame sha256 of the decoded arrays (read until read() fails) and the set of all
    decoded frame shapes;
    with write_dir, frame t is written to write_dir/%08d.jpg (JPEG quality 95)."""
    cap = cv2.VideoCapture(str(path))
    hashes, shapes = [], set()
    try:
        while True:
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


def _extract(videos_zip: Path, member: str, scratch: Path) -> Path:
    scratch.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".mp4", dir=scratch)
    try:
        with os.fdopen(fd, "wb") as f, zipfile.ZipFile(videos_zip) as z, z.open(member) as src:
            shutil.copyfileobj(src, f, 1 << 20)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return Path(tmp)


def prepare_one(uid: str, anno: dict, videos_zip: Path, member: str, out: Path, kf_out: Path,
                scratch: Path, vis: dict | None = None, kfv_out: Path | None = None
                ) -> str | int | None:
    """Writes out/<uid> and kf_out/<uid> (and kfv_out/<uid> from the visible anno vis);
    returns a skip reason (nothing left), or on success None (no vis) / the number of
    dropped visible rows. Raises Stop for a whole-run failure."""
    md = anno["metadata"]
    if md.get("data_path") != f"{uid}.mp4":
        raise Stop(f"{uid}: metadata.data_path {md.get('data_path')!r}")
    n_meta = int(md["number_of_frames"])
    skip = None
    try:
        rows = convert_gt(anno["entities"])
    except UnknownLabel as e:
        raise Stop(f"{uid}: {e}") from None
    except RepeatedId as e:
        if vis is None:
            return f"repeated id ({e})"
        rows, skip = [], f"repeated id ({e})"
    if vis is not None:
        vmd = vis["metadata"]
        if vmd.get("data_path") != f"{uid}.mp4":
            raise Stop(f"{uid}: visible metadata.data_path {vmd.get('data_path')!r}")
        try:
            vis_rows, dropped = visible_kf_rows(vis["entities"], key_frames(rows))
        except UnknownLabel as e:
            raise Stop(f"{uid}: visible: {e}") from None
        except RepeatedId as e:
            skip = skip or f"visible repeated id ({e})"
    if skip is not None:
        return skip
    bad = [r[0] for r in rows if not 1 <= r[0] <= n_meta]
    if bad:
        raise Stop(f"{uid}: frame_idx outside [0, {n_meta}): {bad[0] - 1}")
    if vis is not None:
        vbad = [int(e["blob"]["frame_idx"]) for e in vis["entities"]
                if not 0 <= int(e["blob"]["frame_idx"]) < n_meta]
        if vbad:
            raise Stop(f"{uid}: visible frame_idx outside [0, {n_meta}): {vbad[0]}")
    kf = key_frames(rows)
    if not kf:
        raise Stop(f"{uid}: no annotated entity")
    seq = out / uid
    (seq / "img1").mkdir(parents=True)
    tmp = _extract(videos_zip, member, scratch)
    try:
        hashes, shapes = decode(tmp, seq / "img1")
        if len(hashes) != n_meta:
            shutil.rmtree(seq)
            return f"frame count {len(hashes)} != metadata {n_meta}"
        W, H = int(md["resolution"]["width"]), int(md["resolution"]["height"])
        sizes = {sh[:2] for sh in shapes}
        if sizes != {(H, W)}:
            raise Stop(f"{uid}: decoded size(s) (h, w) {sorted(sizes)} != metadata {W}x{H}")
        hashes_b, _ = decode(tmp, None)
        if hashes_b != hashes:
            raise Stop(f"{uid}: pass B decode differs from pass A")
    finally:
        tmp.unlink(missing_ok=True)
    (seq / "gt").mkdir()
    (seq / "gt" / "gt.txt").write_text(gt_text(rows))
    (seq / "seqinfo.ini").write_text(seqinfo(uid, md["fps"], n_meta, W, H))
    kseq = kf_out / uid
    (kseq / "gt").mkdir(parents=True)
    (kseq / "gt" / "gt.txt").write_text(gt_text(renumber(rows, kf)))
    (kseq / "seqinfo.ini").write_text(seqinfo(uid, md["fps"], len(kf), W, H))
    if vis is None:
        return None
    vseq = kfv_out / uid
    (vseq / "gt").mkdir(parents=True)
    (vseq / "gt" / "gt.txt").write_text(gt_text(vis_rows))
    (vseq / "seqinfo.ini").write_text(seqinfo(uid, md["fps"], len(kf), W, H))
    return dropped


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _nonempty(p: Path) -> bool:
    return p.exists() and (not p.is_dir() or any(p.iterdir()))


def prepare(a) -> int:
    finals = [a.out, a.kf_out] + ([a.kfv_out] if a.visible_zip is not None else [])
    for p in finals:
        if _nonempty(p):
            print(f"{p} exists and is not empty", file=sys.stderr)
            return 2
    parts = [Path(str(p) + ".partial") for p in finals]
    for p in parts:
        shutil.rmtree(p, ignore_errors=True)
        p.mkdir(parents=True)
    out_p, kf_p = parts[:2]
    kfv_p = parts[2] if a.visible_zip is not None else None
    try:
        order = sample_order(eligible(a.anno_zip, a.videos_zip))
        videos = _members(a.videos_zip, _VIDEO_RE)
        vis_members = _members(a.visible_zip, _ANNO_RE) if kfv_p is not None else None
        done, skips, keyf, dropped = [], [], {}, {}
        for uid in order[a.start:a.stop]:
            if len(done) == a.n:
                break
            anno = load_anno(a.anno_zip, uid)
            vis = None
            if vis_members is not None:
                if uid not in vis_members:
                    raise Stop(f"{uid}: no visible JSON in {a.visible_zip}")
                with zipfile.ZipFile(a.visible_zip) as z:
                    vis = json.loads(z.read(vis_members[uid]))
            reason = prepare_one(uid, anno, a.videos_zip, videos[uid], out_p, kf_p, a.scratch,
                                 vis, kfv_p)
            if not isinstance(reason, str):
                if vis is not None:
                    dropped[uid] = reason
                done.append(uid)
                keyf[uid] = key_frames(convert_gt(anno["entities"]))
                print(f"ok {uid}", flush=True)
            else:
                skips.append((uid, reason))
                print(f"skip {uid}\t{reason}", file=sys.stderr, flush=True)
                if len(skips) > SKIP_LIMIT:
                    raise Stop(f"skip limit: {len(skips)} skips > {SKIP_LIMIT}")
        if len(done) < a.n and not a.allow_fewer:
            raise Stop(f"not enough videos: {len(done)} < {a.n}")
        if not done:
            raise Stop("no video passed")
        (out_p / "keyframes.json").write_text(json.dumps(keyf, sort_keys=True) + "\n")
        if kfv_p is not None:
            (kfv_p / "dropped.json").write_text(json.dumps(dropped, sort_keys=True) + "\n")
    except Stop as e:
        print(f"STOP: {e}", file=sys.stderr)
        for p in parts:
            shutil.rmtree(p, ignore_errors=True)
        return 1
    except BaseException:
        for p in parts:
            shutil.rmtree(p, ignore_errors=True)
        raise
    for part, final in zip(parts, finals):
        if final.exists():
            final.rmdir()                       # empty (checked above)
        final.parent.mkdir(parents=True, exist_ok=True)
        os.replace(part, final)
    stop = "" if a.stop is None else f" stop={a.stop}"
    _atomic_write(a.skips, f"# start={a.start} n={a.n}{stop}\n" + "".join(f"{u}\t{r}\n" for u, r in skips))
    _atomic_write(a.manifest, "".join(u + "\n" for u in done))
    print(f"prepared {len(done)} videos, {len(skips)} skips", flush=True)
    return 0


# ---------------------------------------------------------------- CLI

def _positive(v: str) -> int:
    n = int(v)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {n}")
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("bbcheck", "prepare"):
        p = sub.add_parser(name)
        p.add_argument("--anno-zip", type=Path, default=RAW / "anno_amodal.zip")
        p.add_argument("--videos-zip", type=Path, default=RAW / "videos.zip")
        if name == "bbcheck":
            p.add_argument("--uids", nargs="+", required=True)
        else:
            p.add_argument("--n", type=_positive, required=True)
            p.add_argument("--start", type=int, default=0,
                           help="first sample-order position (smoke runs outside the sample)")
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--kf-out", type=Path, required=True)
            p.add_argument("--manifest", type=Path, required=True)
            p.add_argument("--skips", type=Path, default=None,
                           help="default data_manifest/d24_pp22_skips.txt; required with --stop or --visible-zip")
            p.add_argument("--scratch", type=Path, default=Path("runs/scratch"))
            p.add_argument("--stop", type=int, default=None,
                           help="positions >= STOP are never used")
            p.add_argument("--allow-fewer", action="store_true",
                           help="with --stop: fewer than N passing videos is success")
            p.add_argument("--visible-zip", type=Path, default=None)
            p.add_argument("--kfv-out", type=Path, default=None)
            prep = p
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        if (a.visible_zip is None) != (a.kfv_out is None):
            prep.error("--visible-zip and --kfv-out go together")
        if a.allow_fewer and a.stop is None:
            prep.error("--allow-fewer needs --stop")
        if a.stop is not None and a.stop <= a.start:
            prep.error("--stop must be > --start")
        if a.skips is None:
            if a.stop is not None or a.visible_zip is not None:
                prep.error("--stop / --visible-zip (D25) need an explicit --skips (never D24's default)")
            a.skips = Path("data_manifest/d24_pp22_skips.txt")
        return prepare(a)
    order = sample_order(eligible(a.anno_zip, a.videos_zip))
    for uid in a.uids:
        if uid not in order or order.index(uid) < SAMPLE_REACH:
            print(f"refused {uid}: not eligible or sample-order position < {SAMPLE_REACH}",
                  file=sys.stderr)
            return 2
    for uid in a.uids:
        print(json.dumps({"position": order.index(uid), **bbcheck(uid, a.anno_zip)},
                         sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
