"""D21 (Goal 15) reported times, OC-164: not gated.

From results/d21_e2e_time.csv: per arm, mean over the 20 train2 sequences of the per-sequence
median (gated arms, 3 repeats) or single value (report arms) of end-to-end, detector forward,
decode and tracker ms per frame; calls and light frames per pass; the spread of the 3 repeats
of the gated arms ((max - min) / median of e2e, per sequence: mean and max); the gated
difference D10 - LK stride 8 per sequence (mean, bootstrap 95% CI with seed 20261203, number of
sequences where D10 is slower); and the share of the difference that is decode.
Run: .venv/bin/python research/diagnostics/d21_reported_times.py
"""
import csv
from collections import defaultdict

import numpy as np

rows = list(csv.DictReader(open("results/d21_e2e_time.csv")))
by = defaultdict(list)
for r in rows:
    by[(r["seq"], r["arm"])].append(r)
seqs = sorted({r["seq"] for r in rows})
arms = ["lk_s1", "lk_s4", "lk_s8", "lk_s12", "d10_s12"]


def per_seq(arm, col):
    return np.array([np.median([float(r[col]) / float(r["frames"]) if col != "e2e_ms_per_frame"
                                else float(r[col]) for r in by[(q, arm)]]) for q in seqs])


print(f"sequences {len(seqs)}, frames {sum(int(by[(q, 'lk_s8')][0]['frames']) for q in seqs)}")
print("arm      e2e     det   decode  track   calls  light_frames  (ms per frame; mean over sequences)")
for a in arms:
    e, d, c, t = (per_seq(a, k) for k in ("e2e_ms_per_frame", "det_ms", "decode_ms", "track_ms"))
    calls = sum(int(by[(q, a)][0]["calls"]) for q in seqs)
    light = sum(int(by[(q, a)][0]["light_frames"]) for q in seqs)
    print(f"{a:8s} {e.mean():7.3f} {d.mean():7.3f} {c.mean():6.3f} {t.mean():6.3f} {calls:7d} {light:13d}")
for a in ("d10_s12", "lk_s8"):
    sp = np.array([(lambda v: (max(v) - min(v)) / np.median(v))(
        [float(r["e2e_ms_per_frame"]) for r in by[(q, a)]]) for q in seqs])
    print(f"repeat spread {a}: mean {sp.mean():.4f}, max {sp.max():.4f} ((max-min)/median of 3)")
diff = per_seq("d10_s12", "e2e_ms_per_frame") - per_seq("lk_s8", "e2e_ms_per_frame")
idx = np.random.default_rng(20261203).integers(0, len(seqs), size=(10000, len(seqs)))
m = diff[idx].mean(axis=1)
print(f"D10 - LK8 e2e: mean {diff.mean():.4f} CI [{np.percentile(m, 2.5):.4f}, {np.percentile(m, 97.5):.4f}]"
      f", D10 slower on {int((diff > 0).sum())} of {len(seqs)}")
for col in ("det_ms", "decode_ms", "track_ms"):
    dd = per_seq("d10_s12", col) - per_seq("lk_s8", col)
    print(f"D10 - LK8 {col} per frame: mean {dd.mean():.4f}")
print(f"ratio D10 / LK8 e2e (means): {per_seq('d10_s12', 'e2e_ms_per_frame').mean() / per_seq('lk_s8', 'e2e_ms_per_frame').mean():.4f}")
