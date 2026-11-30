"""D17 grounding diagnostic (exploratory, SportsMOT train only): are the identity switches of D16
attempt 03 (NanoTrack, no threshold) and of the D10 base concentrated where a track's box overlaps
another track's box?

Reads the A-pass tracker files of stride 12 phase 0 for all 45 train sequences: runs/d16_dev/attempt03_A
and, for D10, the dev base tracker files given as the second argument. Per frame, every GT box is
matched to the reported track with the highest IoU >= 0.5 (greedy by IoU). A switch is a GT id whose
matched track id differs from the one it was last matched to. For each switch, "overlapped" means
the newly matched track's box at that frame has IoU >= AMB with another reported track's box. The
base rate is the share of all matched (GT, track) pairs whose track box overlaps another at IoU >= AMB.
No TrackEval metric is computed. Usage:
  .venv/bin/python research/diagnostics/d17_overlap_diag.py RUNS_SOT RUNS_D10 [AMB]
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sdb.track import iou_matrix  # noqa: E402

DATA = Path("data/sportsmot/train")


def load(path, gt=False):
    a = np.loadtxt(path, delimiter=",", ndmin=2)
    out = defaultdict(list)
    for r in a:
        out[int(r[0])].append((int(r[1]), r[2], r[3], r[2] + r[4], r[3] + r[5]))
    return {f: (np.array([v[0] for v in L]), np.array([v[1:] for v in L], np.float32)) for f, L in out.items()}


def stats(runs, amb):
    sw = sw_ov = pairs = pairs_ov = 0
    for seq in sorted(p.name for p in DATA.iterdir()):
        gt = load(DATA / seq / "gt" / "gt.txt")
        tr = load(Path(runs) / f"{seq}.txt")
        last = {}
        for f in sorted(gt):
            gids, gb = gt[f]
            if f not in tr:
                continue
            tids, tb = tr[f]
            iou = iou_matrix(gb, tb)
            tt = iou_matrix(tb, tb)
            np.fill_diagonal(tt, 0)
            ov = tt.max(axis=1) >= amb if len(tb) > 1 else np.zeros(len(tb), bool)
            used = set()
            for gi, ti in sorted(zip(*np.nonzero(iou >= 0.5)), key=lambda p: -iou[p]):
                if gi in used or ("t", ti) in used:
                    continue
                used.add(gi); used.add(("t", ti))
                g, t = int(gids[gi]), int(tids[ti])
                pairs += 1; pairs_ov += int(ov[ti])
                if g in last and last[g] != t:
                    sw += 1; sw_ov += int(ov[ti])
                last[g] = t
    return sw, sw_ov, pairs, pairs_ov


if __name__ == "__main__":
    amb = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
    for name, runs in (("sot attempt 03", sys.argv[1]), ("D10 base", sys.argv[2])):
        sw, sw_ov, pairs, pairs_ov = stats(runs, amb)
        print(f"{name}: switches {sw}, overlapped at IoU >= {amb}: {sw_ov} ({sw_ov / max(sw, 1):.3f}); "
              f"matched pairs {pairs}, overlapped {pairs_ov} ({pairs_ov / max(pairs, 1):.3f})")
