"""Per-video frame checksums for a prepared PersonPath22 tree (data_manifest/*_frames.sha256 format).

Usage: python research/diagnostics/pp22_frames_sha256.py VIDEOS_TXT DATA_DIR
Prints, per uid of VIDEOS_TXT in list order, `<sha256>  <frame count>  DATA_DIR/<uid>/img1`, the sha256 taken
over each frame's file name then file bytes in sorted name order (the rule of data_manifest/d24_pp22_frames.sha256).
"""
import hashlib
import sys
from pathlib import Path


def main(videos: str, data: str) -> None:
    uids = [x.strip() for x in Path(videos).read_text().splitlines() if x.strip()]
    for uid in uids:
        d = Path(data) / uid / "img1"
        h = hashlib.sha256()
        files = sorted(p for p in d.iterdir() if p.is_file())
        for p in files:
            h.update(p.name.encode())
            h.update(p.read_bytes())
        print(f"{h.hexdigest()}  {len(files)}  {data}/{uid}/img1")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].rstrip("/"))
