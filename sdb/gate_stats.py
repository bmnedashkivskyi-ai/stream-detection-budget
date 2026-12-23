"""Gate statistics from the raw schedule CSV (sdb.run_schedules output).

Implements the metric texts of research/gates/G-0001..G-0003.toml, G-0013.toml and G-0016.toml.

Usage: python -m sdb.gate_stats MODE CSV [CSV ...]
       python -m sdb.gate_stats validity CSV [CSV ...] --sha HEX [--expect-seqs NAME ...]
MODE is G-0001, G-0002, G-0003, G-0013 (exactly one CSV) or proxy, proxy-s8
(dev; one or more CSVs, concatenated). validity checks the concatenated rows
(frames constant per sequence, trigger calls <= 1 + (frames-1)//budget with
--budget {12,16}, default 16, config sha, expected sequence set, no duplicate
rows) and prints "validity ok" (exit 0) or the violations (exit 1). The value
is printed last, via repr(). Gate modes G-0001..G-0003 need exactly 25
sequences, each with 1 every row, 16 stride16 rows (phases 0..15) and 1
trigger row; otherwise the value is -1000000000.0. proxy needs >= 1 sequence
with the same per-sequence completeness, and prints two lines. The old modes
accept stride16 rows only.
G-0013 (D5, seed 20261106) needs exactly 25 sequences, each with 8 stride8 rows
(phases 0..7) and 1 trigger row with calls <= 1 + (frames-1)//12; every and
stride12 rows are ignored and stride16 rows are rejected. G-0014 (D6, research/gates/
G-0014.toml) and G-0015 (D7) are the same computation, same seed.
G-0016 (D8, seed 20261107) takes two CSVs, D8CSV then D7CSV: per sequence T = mean HOTA
of the 12 stride12 rows (phases 0..11) of the first, S8 = mean HOTA of the 8 stride8 rows
(phases 0..7) of the second; other schedules are ignored; exactly 25 sequences in each
(the same set) and exactly one row per phase, else -1000000000.0. Value = 2.5th percentile
of 10000 bootstrap means of T - S8. G-0017 (D9, same seed and statistic; the first CSV is the light-carrier
stride12 file) is computed exactly like G-0016. proxy-d8 BASE ATTEMPT is the same statistic on dev
(BASE stride8 rows vs ATTEMPT stride12 rows, any sequence count >= 1) and prints
"proxy_d8_mean_diff" then "proxy_d8_ci_lower" (the value, last).
proxy-s8 has the same per-sequence completeness for >= 1 sequence and prints
"proxy_s8_diff <mean T - mean S8>".
D10 (SportsMOT, seed 20261110; research/gates/G-0018.toml, G-0019.toml): G-0018 CAND LK is the
G-0016 statistic with the D10 seed on exactly 45 sequences (CAND stride12 12 phases, LK stride8
8 phases; else -1000000000.0). G-0019 CAND LK is the mean over the 45 sequences of
(mean IDSW of the 12 CAND stride12 rows - mean IDSW of the 8 LK stride8 rows), else +1000000000.0.
proxy-d10 BASE ATTEMPT (dev, any n >= 2 sequences, the two files must have the same sequences,
else exit 1) prints proxy_d10_boot_lower (bootstrap lower bound of d = ATTEMPT stride12 HOTA
mean - BASE stride8 HOTA mean), proxy_d10_t_lower (mean - t(0.975, n-1) sd(ddof=1) / sqrt(n)),
proxy_d10_loo_min_lower (minimum over left-out sequences of the bootstrap lower bound on the
other n-1, then the sequence), proxy_d10_idsw_diff (mean of the IDSW differences), and
"pin_ok True|False" last (all of boot, t, loo > -1 and idsw <= 0).
D11 (SportsMOT, seed 20261113; research/gates/G-0020.toml, G-0021.toml, G-0022.toml): G-0020 CAND LK
is G-0018 with seed 20261113; G-0021 CAND LK is G-0019 (else +1000000000.0); G-0022 CAND LK is the
mean over the 45 sequences of (mean MOTA of the 12 CAND stride12 rows - mean MOTA of the 8 LK
stride8 rows), else -1000000000.0. proxy-d11 BASE ATTEMPT is proxy-d10 with seed 20261113 plus
proxy_d11_mota_diff (mean of the MOTA differences) before "pin_ok True|False" (last; all of boot,
t, loo > -1, idsw <= 0 and mota >= 1; owner Ruling 2026-11-13, OC-099).
D12: G-0023, G-0024, G-0025 CAND LK are G-0020, G-0021, G-0022 (same statistics, same seed).
D13: G-0026, G-0027, G-0028 CAND LK are G-0020, G-0021, G-0022 (same statistics, same seed).
D14 (research/gates/G-0029.toml..G-0031.toml): G-0029, G-0030, G-0031 CAND LK12 take per sequence
the mean of HOTA, MOTA, IDSW over the 12 stride12 rows (phases 0..11) of CAND minus that of LK12
(other schedules ignored); exactly 45 sequences, the same set, else -1000000000.0 (G-0029, G-0030)
or +1000000000.0 (G-0031). G-0029 = 2.5th percentile of 10000 bootstrap means (seed 20261117);
G-0030 and G-0031 = the mean difference.
D15 (research/gates/G-0032.toml..G-0034.toml): G-0032, G-0033, G-0034 CAND BASE are G-0029, G-0030,
G-0031 with seed 20261124 (CAND = the lightb file, BASE = the D10 light-carrier file).
proxy-d15 BASE CAND (dev; note the order) prints "hota_ci_lower", "mota_mean", "idsw_mean" (the
G-0032, G-0033, G-0034 values of CAND against BASE, sentinels on invalid files) and
"pin_ok True|False" last: hota_ci_lower > 0 and mota_mean > 0 and idsw_mean <= 0 (OC-118).
D16 (research/gates/G-0035.toml..G-0037.toml): G-0035, G-0036, G-0037 CAND BASE (CAND = the sot file,
BASE = the D10 light-carrier file, MOT17 train) take per sequence the mean of HOTA, MOTA, IDSW over the
12 stride12 rows (phases 0..11) of CAND minus that of BASE (other schedules ignored); value = the mean of
these differences over the sequences sorted by name (no resampling). Both files must have exactly the 7
sequences MOT17-02, -04, -05, -09, -10, -11, -13, else -1000000000.0 (G-0035, G-0036) or +1000000000.0
(G-0037). proxy-d16 BASE CAND (dev, 45 SportsMOT train sequences; note the order) prints
"hota_ci_lower" (2.5th percentile of 10000 bootstrap means of the HOTA differences, seed 20261125),
"mota_mean", "idsw_mean" (sentinels on invalid files, as G-0032..G-0034) and "pin_ok True|False" last:
hota_ci_lower > 0 and mota_mean > 0 and idsw_mean <= 0.
D17 (research/gates/G-0038.toml..G-0040.toml): G-0038, G-0039, G-0040 CAND BASE are G-0035, G-0036,
G-0037 (CAND = the sotg file, BASE = the D10 light-carrier file, MOT17 train); the dev pin check is
proxy-d16 BASE CAND (same rule and seed).
D18 (research/gates/G-0041.toml, G-0042.toml, G-0044.toml; G-0043 is withdrawn): G-0041, G-0042, G-0044
CAND BASE, CAND = results/d18_mot17_lights.csv (stride12, 12 phases), BASE = results/d18_mot17_lk8.csv
(stride8, 8 phases), the 7 MOT17 train sequences, per-sequence difference of the CAND mean minus the BASE
mean, value = their mean over the sequences sorted by name (no resampling): HOTA (G-0041), IDSW (G-0042),
detector time per frame (G-0044: per row (calls * E + light_frames * L) / frames, E and L from
results/d18_mot17_cache_ms.csv, light_frames from CAND's .timing.json; BASE rows have no light frames).
Sentinels -1e9 / +1e9 / +1e9, also for G-0044 when a timing job, its light_frames or a cache_ms sequence
is missing. proxy-d18 BASE CAND (dev, 45 SportsMOT train sequences, BASE = results/d10_dev_base.csv
stride8 rows) prints hota_ci_lower (seed 20261125), idsw_mean, time_cand, time_base, time_diff (E, L from
runs/dets/sportsmot_train and runs/dets_light/sportsmot_train, mean ms_per_frame, frame 1 excluded) and
"pin_ok True|False" last: hota_ci_lower > -1 and idsw_mean <= 0 and time_diff < 0.
D19 (research/gates/G-0045.toml, G-0046.toml): G-0045, G-0046 CAND BASE, CAND = results/d19_val_d10.csv
(stride12, 12 phases), BASE = results/d19_val_lk4.csv (stride4, 4 phases), exactly the 25 DanceTrack val
sequences (D19_SEQS) in both (other schedules ignored), d = per sequence (CAND phase mean - BASE phase mean) in
sequence-name order: G-0045 = 2.5th percentile of 10000 bootstrap means of the HOTA d (seed 20261125),
G-0046 = mean of the IDSW d. Sentinels -1e9 (G-0045) / +1e9 (G-0046) on any invalid file, a wrong phase
count, or a sequence set other than the 25 of D19_SEQS (data/dancetrack/val).
D20 (research/gates/G-0047.toml, G-0048.toml): G-0047, G-0048 CAND BASE, CAND = results/d20_train2_d10.csv
(stride12, 12 phases), BASE = results/d20_train2_lk8.csv (stride8, 8 phases), exactly the 20 DanceTrack train2
sequences (D20_SEQS) in both (other schedules ignored), d = per sequence (CAND phase mean - BASE phase mean) in
sequence-name order: G-0047 = 2.5th percentile of 10000 bootstrap means of the HOTA d (seed 20261202),
G-0048 = mean of the IDSW d. Sentinels -1e9 (G-0047) / +1e9 (G-0048) on any invalid file, a wrong phase
count, or a sequence set other than the 20 of D20_SEQS.
D21 (research/gates/G-0049.toml): G-0049 CSV, CSV = results/d21_e2e_time.csv (sdb.e2e_time; one row per
(seq, arm, repeat)). Only rows of arms d10_s12 and lk_s8 enter: exactly the 20 sequences of D21_SEQS, each
with exactly 3 rows of each of the two arms, repeats 1, 2, 3, and finite e2e_ms_per_frame; otherwise +1e9.
d = per sequence (median of the 3 d10_s12 e2e_ms_per_frame - median of the 3 lk_s8) in sequence-name
order; value = 97.5th percentile of 10000 bootstrap means (seed 20261203), ms per frame.
D23 (RT-DETR, research/gates/G-0050..G-0052.toml; seed 20261208, 10000 draws of rng.integers over the
sequences in name order, 2.5th percentile):
pin-d23 CSV_0.3 CSV_0.4 CSV_0.5 CSV_0.6 CSV_0.7 (dev sweep): each CSV holds only schedule every rows
(phase -1), one per sequence, exactly the 20 train1 sequences (D23_TRAIN1_SEQS), finite HOTA; its
<csv>.meta.json has tracker lk, det_score equal to its position's threshold and the same dets_sha256 as
the other four; otherwise exit 2. Prints "det_score=<t> mean_hota=<repr>" per threshold and last
"pin=<t>": the highest mean per-sequence HOTA, ties to the lower threshold.
G-0050, G-0051 CAND BASE --det-score T: CAND = results/d23_train2_d10.csv (stride12, 12 phases, meta tracker
light), BASE = results/d23_train2_lk.csv (stride8, 8 phases, meta tracker lk; other schedules ignored);
d = per sequence CAND phase mean - BASE phase mean; G-0050 = CI lower of the HOTA d, G-0051 = mean of the
IDSW d. G-0052 LKFILE --det-score T: d = 8-phase-mean stride8 - 12-phase-mean stride12 HOTA of the LK file;
CI lower. Sentinels -1e9 (G-0050, G-0052) / +1e9 (G-0051) on: an invalid file, a wrong phase count, a
sequence set other than the 20 of D23_SEQS (train2), a missing or unreadable <csv>.meta.json, a meta
det_score other than T, a meta tracker other than the arm's, or a meta dets_sha256 other than the lines of
data_manifest/d23_train2_rtdetr.sha256 (D23_MANIFEST: exactly one "<sha256>  runs/dets_rtdetr/train2/<seq>.npz"
line per D23_SEQS sequence and nothing else; written by scripts/d23_train2.sh after compare_dets).
G-0050 and G-0051 are also the sentinel unless the CAND meta's carrier_config_sha256 is the sha256 of
configs/d10_attempt01.json (D23_CARRIER), its light_dets_sha256 equals the 20 train2 light lines
"<sha256>  runs/dets_light/train2/<seq>.npz" of data_manifest/README.md (D23_LIGHT_MANIFEST: exactly one per
D23_SEQS sequence, no other train2 light line), and the CAND and BASE metas name the same non-empty
git_commit.
D24 (PersonPath22, research/gates/G-0053..G-0055.toml; seed 20261209): G-0053, G-0054 CAND BASE and G-0055 LKFILE
--det-score T are G-0050, G-0051, G-0052 with CAND = results/d24_pp22_d10.csv, BASE / LKFILE =
results/d24_pp22_lk.csv, the 40 uids of data_manifest/d24_pp22_videos.txt (D24_SEQS, name order), the RT-DETR
manifest data_manifest/d24_pp22_rtdetr.sha256 ("<sha256>  runs/dets_rtdetr/pp22/<uid>.npz", exactly one per uid),
the light manifest data_manifest/d24_pp22_light.sha256 ("<sha256>  runs/dets_light/pp22/<uid>.npz", G-0053/54),
and one more sentinel condition: every input meta's eval_frames_sha256 is D24_KEYFRAMES_SHA256 (the committed
sha256 of data/personpath22/keyframes.json, run_schedules --eval-frames). det_score is the literal 0.6 of the
gate text (D24_DET_SCORE): the meta's and --det-score (the CLI refuses any other value).
D25 (PersonPath22 light threshold and visible boxes, research/gates/G-0056..G-0058.toml; seed 20261210, 10000 draws of
rng.integers over the 40 gate uids in name order, 2.5th percentile; sentinel -1e9 for all three):
pin-d25 CSV_0.3 CSV_0.4 CSV_0.5 CSV_0.6 CSV_0.7 (dev): the D10 stride12 files at light_score 0.3 .. 0.7 in that
order (configs/d25_light03.json, d25_light04.json, d10_attempt01.json, d25_light06.json, d25_light07.json:
D25_CONFIGS). Each needs 12 finite phases for exactly the uids of data_manifest/d25_pp22_dev_videos.txt and a meta
with tracker light, det_score 0.6, carrier_config_sha256 = sha256 of its position's config, dets_sha256 /
light_dets_sha256 = data_manifest/d25_pp22_dev_{rtdetr,light}.sha256, eval_frames_sha256 / eval_gt_sha256 = the
keyframes.json and amodal key-frame (_kf) lines of data_manifest/d25_pp22_dev_gt.sha256, one git_commit for all
five; otherwise exit 2. Prints "light_score=<t> mean_hota=<repr>" (mean over uids of the 12-phase mean) per
threshold and last "pin=<t>": the highest mean; ties to the threshold nearest 0.5, then the lower.
G-0056 CAND BASE, G-0057 CAND BASE, G-0058 CAND REF, each --det-score 0.6 --light-score T (T the pin, a literal
of the gate text; the CLI refuses another det_score, a T outside 0.3 .. 0.7, and G-0058 at T 0.5, withdrawn):
CAND = the D10 stride12 file at T, BASE = the LK file (stride8 rows used), REF = the D10 stride12 file at 0.5.
G-0056 = CI lower of d = 12-phase-mean CAND - 8-phase-mean LK stride8 HOTA (amodal: results/d25_gate_d10.csv,
d25_gate_lk.csv); G-0057 the same on the visible files (sdb.rescore output: *_vis.csv); G-0058 = CI lower of
d = 12-phase-mean CAND - 12-phase-mean REF HOTA (amodal). Read at evaluation: the uids of
data_manifest/d25_pp22_gate_videos.txt (exactly 40), data_manifest/d25_pp22_gate_gt.sha256 (sha256sum lines of
data/personpath22_d25/<uid>/gt/gt.txt, data/personpath22_d25/keyframes.json, data/personpath22_d25_kf/<uid>/gt/gt.txt,
data/personpath22_d25_kfv/<uid>/gt/gt.txt and data/personpath22_d25_kfv/dropped.json, nothing else, each per-uid kind
exactly the 40), data_manifest/d25_pp22_gate_{rtdetr,light}.sha256 ("<sha256>  runs/dets_{rtdetr,light}/pp22_d25/
<uid>.npz", exactly the 40). Sentinel on any of these missing or malformed, a wrong phase count or uid set, or a meta
(both arms) other than: the arm's tracker (light / lk; REF light), det_score 0.6, dets_sha256 = the RT-DETR lines,
eval_frames_sha256 = the keyframes.json line, eval_gt_sha256 = the _kf lines (G-0056, G-0058) or the _kfv lines
(G-0057); for D10 arms light_dets_sha256 = the light lines and carrier_config_sha256 = sha256 of the config of T
(CAND) or of 0.5 (REF); and the same non-empty git_commit in both metas.
D26 (MOTSynth, research/gates/G-0059..G-0061.toml; seed 20261218, 10000 draws of rng.integers over the 40 sequences
in name order, 2.5th percentile): G-0059, G-0060 CAND BASE and G-0061 LKFILE, each --det-score 0.6 (the gate text's
literal; the CLI refuses another value), are G-0053, G-0054, G-0055 with CAND = results/d26_motsynth_d10.csv (D10
stride12, 12 phases), BASE / LKFILE = results/d26_motsynth_lk.csv (stride8 and stride12 rows used), scored on every
frame. Read at evaluation: the sequences of data_manifest/d26_motsynth_videos.txt (exactly 40 ms<NNN>),
data_manifest/d26_motsynth_gt.sha256 (exactly one "<sha256>  data/motsynth/<seq>/gt/gt.txt" line per sequence and one
"<sha256>  data/motsynth/keyframes.json" line, nothing else), data_manifest/d26_motsynth_{rtdetr,light}.sha256
("<sha256>  runs/dets_{rtdetr,light}/motsynth/<seq>.npz", exactly the 40). Sentinel -1e9 (G-0059, G-0061) / +1e9
(G-0060) on any of these missing or malformed, a wrong phase count or sequence set, or a meta other than: the arm's
tracker (light / lk), det_score 0.6, dets_sha256 = the RT-DETR lines, eval_frames_sha256 = the keyframes.json line,
eval_gt_sha256 = the gt.txt lines, a non-empty git_commit (the same in both metas); for the D10 meta also
carrier_config_sha256 = sha256 of configs/d10_attempt01.json and light_dets_sha256 = the light lines.
D27 (Caltech, research/gates/G-0062..G-0064.toml; seed 20261223, 10000 draws of rng.integers over the 40 sequences
in name order, 2.5th percentile): G-0062, G-0063 CAND BASE and G-0064 LKFILE, each --det-score 0.6 (the gate text's
literal; the CLI refuses another value), are G-0053, G-0054, G-0055 with CAND = results/d27_caltech_d10.csv (D10
stride12, 12 phases), BASE / LKFILE = results/d27_caltech_lk.csv (stride8 and stride12 rows used), scored on every
frame. Read at evaluation: the sequences of data_manifest/d27_caltech_videos.txt (exactly 40 c<NN>_V<NNN>),
data_manifest/d27_caltech_gt.sha256 (exactly one "<sha256>  data/caltech/<seq>/gt/gt.txt" line per sequence and one
"<sha256>  data/caltech/keyframes.json" line, nothing else), data_manifest/d27_caltech_{rtdetr,light}.sha256
("<sha256>  runs/dets_{rtdetr,light}/caltech/<seq>.npz", exactly the 40). Sentinel -1e9 (G-0062, G-0064) / +1e9
(G-0063) on any of these missing or malformed, a wrong phase count or sequence set, or a meta other than: the arm's
tracker (light / lk), det_score 0.6, dets_sha256 = the RT-DETR lines, eval_frames_sha256 = the keyframes.json line,
eval_gt_sha256 = the gt.txt lines, a non-empty git_commit (the same in both metas); for the D10 meta also
carrier_config_sha256 = sha256 of configs/d10_attempt01.json and light_dets_sha256 = the light lines.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats as _st

BAD = -1000000000.0
N_SEQ = 25
SEED = 20261105
SEED_D5 = 20261106
SEED_D8 = 20261107
SEED_D10 = 20261110
SEED_D11 = 20261113
MOTA_MARGIN_D11 = 1.0
BAD_HI = 1000000000.0
CAP_BUDGET_D5 = 12
S8_STRIDES = {"stride8": 8, "stride12": 12}


def _load(paths, strides=None):
    """Return {seq: {'every': [..], 'trigger': [..], 'stride': {K: {phase: [..]}}}}
    or None. strides maps accepted schedule names to K: the old modes accept
    stride16 only, the D5 modes stride8 and stride12 only; any other schedule,
    or a phase outside 0..K-1, gives None. Each seq also gets 'trig_rows', a
    list of (calls, frames) per trigger row (None entries if the columns are
    absent)."""
    strides = {"stride16": 16} if strides is None else strides
    by_seq: dict = {}
    try:
        for p in paths:
            with open(p, newline="") as fh:
                rd = csv.DictReader(fh)
                if not {"schedule", "phase", "seq", "HOTA"} <= set(rd.fieldnames or []):
                    return None
                for r in rd:
                    h = float(r["HOTA"])
                    if not math.isfinite(h):
                        return None
                    d = by_seq.setdefault(r["seq"], {"every": [], "trigger": [], "stride": {},
                                                     "trig_rows": []})
                    s, ph = r["schedule"], int(r["phase"])
                    if s == "every" and ph == -1:
                        d["every"].append(h)
                    elif s == "trigger" and ph == -1:
                        d["trigger"].append(h)
                        try:
                            d["trig_rows"].append((int(r["calls"]), int(r["frames"])))
                        except (KeyError, ValueError, TypeError):
                            d["trig_rows"].append(None)
                    elif s in strides and 0 <= ph < strides[s]:
                        d["stride"].setdefault(strides[s], {}).setdefault(ph, []).append(h)
                    else:
                        return None
    except (OSError, ValueError, TypeError, csv.Error):
        return None
    return by_seq


def _per_seq(by_seq):
    """Sorted seq names and arrays E, S, T; None if any sequence is incomplete."""
    if not by_seq:
        return None
    seqs = sorted(by_seq)
    E, S, T = [], [], []
    for s in seqs:
        d = by_seq[s]
        if len(d["every"]) != 1 or len(d["trigger"]) != 1:
            return None
        st = d["stride"].get(16, {})
        if sorted(st) != list(range(16)) or any(len(v) != 1 for v in st.values()):
            return None
        E.append(d["every"][0])
        T.append(d["trigger"][0])
        S.append(float(np.mean([st[p][0] for p in range(16)])))
    return seqs, np.array(E), np.array(S), np.array(T)


def _per_seq_s8(by_seq):
    """Sorted seq names and arrays S8, T (D5); None if any sequence lacks exactly
    8 stride8 rows (phases 0..7) or exactly 1 trigger row, or a trigger row
    exceeds 1 + (frames - 1) // 12 calls. every and stride12 rows are ignored."""
    if not by_seq:
        return None
    seqs = sorted(by_seq)
    S8, T = [], []
    for s in seqs:
        d = by_seq[s]
        if len(d["trigger"]) != 1:
            return None
        row = d["trig_rows"][0]
        if row is None or row[0] > 1 + (row[1] - 1) // CAP_BUDGET_D5:
            return None
        st = d["stride"].get(8, {})
        if sorted(st) != list(range(8)) or any(len(v) != 1 for v in st.values()):
            return None
        T.append(d["trigger"][0])
        S8.append(float(np.mean([st[p][0] for p in range(8)])))
    return seqs, np.array(S8), np.array(T)


def _hota_by_phase(path, schedule: str, k: int, col: str = "HOTA"):
    """{seq: [`col` of phases 0..k-1]} for the rows of `schedule` in one CSV; other schedules
    are ignored. None if unreadable, non-finite, a phase is outside 0..k-1, duplicated or
    missing, or there are no such rows."""
    acc: dict = {}
    try:
        with open(path, newline="") as fh:
            rd = csv.DictReader(fh)
            if not {"schedule", "phase", "seq", col} <= set(rd.fieldnames or []):
                return None
            for r in rd:
                if r["schedule"] != schedule:
                    continue
                h, ph = float(r[col]), int(r["phase"])
                if not math.isfinite(h) or not 0 <= ph < k or ph in acc.setdefault(r["seq"], {}):
                    return None
                acc[r["seq"]][ph] = h
    except (OSError, ValueError, TypeError, csv.Error):
        return None
    if not acc or any(sorted(v) != list(range(k)) for v in acc.values()):
        return None
    return {q: [v[p] for p in range(k)] for q, v in acc.items()}


def _d8_diffs(att_path, base_path):
    """Sorted seqs and array d = mean stride12 HOTA (att) - mean stride8 HOTA (base); None if invalid
    or the two files do not have the same sequences."""
    t = _hota_by_phase(att_path, "stride12", 12)
    b = _hota_by_phase(base_path, "stride8", 8)
    if t is None or b is None or set(t) != set(b):
        return None
    seqs = sorted(t)
    return seqs, np.array([np.mean(t[q]) - np.mean(b[q]) for q in seqs])


def _ci_lower(d: np.ndarray, seed: int = SEED_D8) -> float:
    n = len(d)
    idx = np.random.default_rng(seed).integers(0, n, size=(10000, n))
    return float(np.percentile(d[idx].mean(axis=1), 2.5))


def _d10_diffs(cand_path, lk_path, col: str):
    """Sorted seqs and d = mean `col` of the 12 stride12 rows (cand) - mean of the 8 stride8 rows
    (lk) per sequence; None if either file is invalid or the sequence sets differ."""
    t = _hota_by_phase(cand_path, "stride12", 12, col)
    b = _hota_by_phase(lk_path, "stride8", 8, col)
    if t is None or b is None or set(t) != set(b):
        return None
    seqs = sorted(t)
    return seqs, np.array([np.mean(t[q]) - np.mean(b[q]) for q in seqs])


def pin_ok_d10(boot: float, t_lo: float, loo_min: float, idsw: float) -> bool:
    """The owner's pin rule (Ledger Ruling 2026-11-10): all three HOTA bounds > -1 and IDSW <= 0."""
    return bool(boot > -1 and t_lo > -1 and loo_min > -1 and idsw <= 0)


def proxy_d10(base_path, att_path):
    """(boot, t_lower, loo_min, loo_seq, idsw_diff, pin_ok) on dev; None if invalid, the sequence
    sets differ or n < 2."""
    h = _d10_diffs(att_path, base_path, "HOTA")
    i = _d10_diffs(att_path, base_path, "IDSW")
    if h is None or i is None or h[0] != i[0] or len(h[0]) < 2:
        return None
    seqs, d = h
    n = len(d)
    boot = _ci_lower(d, SEED_D10)
    t_lo = float(d.mean() - _st.t.ppf(0.975, n - 1) * d.std(ddof=1) / math.sqrt(n))
    loos = [_ci_lower(np.delete(d, k), SEED_D10) for k in range(n)]
    k = int(np.argmin(loos))
    idsw = float(np.mean(i[1]))
    pin_ok = pin_ok_d10(boot, t_lo, loos[k], idsw)
    return boot, t_lo, loos[k], seqs[k], idsw, pin_ok


def pin_ok_d11(boot: float, t_lo: float, loo_min: float, idsw: float, mota: float) -> bool:
    """The D11 pin rule (Ruling 2026-11-13): the D10 rule and the mean MOTA difference >= +1."""
    return bool(pin_ok_d10(boot, t_lo, loo_min, idsw) and mota >= MOTA_MARGIN_D11)


def proxy_d11(base_path, att_path):
    """(boot, t_lower, loo_min, loo_seq, idsw_diff, mota_diff, pin_ok) on dev, seed 20261113;
    None if invalid, the sequence sets differ or n < 2."""
    h = _d10_diffs(att_path, base_path, "HOTA")
    i = _d10_diffs(att_path, base_path, "IDSW")
    m = _d10_diffs(att_path, base_path, "MOTA")
    if h is None or i is None or m is None or not h[0] == i[0] == m[0] or len(h[0]) < 2:
        return None
    seqs, d = h
    n = len(d)
    boot = _ci_lower(d, SEED_D11)
    t_lo = float(d.mean() - _st.t.ppf(0.975, n - 1) * d.std(ddof=1) / math.sqrt(n))
    loos = [_ci_lower(np.delete(d, k), SEED_D11) for k in range(n)]
    k = int(np.argmin(loos))
    idsw = float(np.mean(i[1]))
    mota = float(np.mean(m[1]))
    return boot, t_lo, loos[k], seqs[k], idsw, mota, pin_ok_d11(boot, t_lo, loos[k], idsw, mota)


D11_GATES = {"G-0020": ("HOTA", BAD), "G-0021": ("IDSW", BAD_HI), "G-0022": ("MOTA", BAD)}
# D12 (research/gates/G-0023.toml..G-0025.toml): the same statistics as G-0020..G-0022
D11_GATES.update({"G-0023": D11_GATES["G-0020"], "G-0024": D11_GATES["G-0021"],
                  "G-0025": D11_GATES["G-0022"]})
# D13 (research/gates/G-0026.toml..G-0028.toml): again the same statistics
D11_GATES.update({"G-0026": D11_GATES["G-0020"], "G-0027": D11_GATES["G-0021"],
                  "G-0028": D11_GATES["G-0022"]})

# D14 (research/gates/G-0029.toml..G-0031.toml): stride12 vs stride12 (cand - LK12), seed 20261117
SEED_D14 = 20261117
D14_GATES = {"G-0029": ("HOTA", BAD), "G-0030": ("MOTA", BAD), "G-0031": ("IDSW", BAD_HI)}


def _d14_diffs(cand_path, lk_path, col: str):
    """Sorted seqs and d = mean `col` of the 12 stride12 rows (cand) - mean of the 12 stride12 rows
    (lk) per sequence; None if either file is invalid or the sequence sets differ."""
    t = _hota_by_phase(cand_path, "stride12", 12, col)
    b = _hota_by_phase(lk_path, "stride12", 12, col)
    if t is None or b is None or set(t) != set(b):
        return None
    seqs = sorted(t)
    return seqs, np.array([np.mean(t[q]) - np.mean(b[q]) for q in seqs])


# D15 (research/gates/G-0032.toml..G-0034.toml): the D14 statistics (lightb - D10 light carrier),
# seed 20261124
SEED_D15 = 20261124
D15_GATES = {"G-0032": ("HOTA", BAD), "G-0033": ("MOTA", BAD), "G-0034": ("IDSW", BAD_HI)}


def proxy_d15(base_path, cand_path) -> list:
    """[hota_ci_lower, mota_mean, idsw_mean, pin_ok] on dev: G-0032, G-0033, G-0034 of CAND against
    BASE (sentinels on invalid files, so pin_ok False), pin_ok = all three gate conditions."""
    h, m, i = (compute(g, [cand_path, base_path])[0] for g in D15_GATES)
    return [h, m, i, bool(h > 0 and m > 0 and i <= 0)]


# D16 (research/gates/G-0035.toml..G-0037.toml): sot - D10 light carrier, stride12 vs stride12, on the
# 7 MOT17 train sequences, mean differences (no resampling); proxy-d16 on dev with seed 20261125
SEED_D16 = 20261125
D16_SEQS = ["MOT17-02", "MOT17-04", "MOT17-05", "MOT17-09", "MOT17-10", "MOT17-11", "MOT17-13"]
D16_GATES = {"G-0035": ("HOTA", BAD), "G-0036": ("MOTA", BAD), "G-0037": ("IDSW", BAD_HI)}


def proxy_d16(base_path, cand_path) -> list:
    """[hota_ci_lower, mota_mean, idsw_mean, pin_ok] on dev: per-sequence 12-phase stride12 mean of CAND
    minus BASE over exactly 45 sequences (the same set); HOTA: bootstrap 2.5th percentile (seed
    20261125), MOTA and IDSW: means; sentinels on invalid files (so pin_ok False)."""
    vals = []
    for col, bad in (("HOTA", BAD), ("MOTA", BAD), ("IDSW", BAD_HI)):
        got = _d14_diffs(cand_path, base_path, col)
        if got is None or len(got[0]) != 45:
            vals.append(bad)
        else:
            vals.append(_ci_lower(got[1], SEED_D16) if col == "HOTA" else float(np.mean(got[1])))
    h, m, i = vals
    return [h, m, i, bool(h > 0 and m > 0 and i <= 0)]


# D17 (research/gates/G-0038.toml..G-0040.toml): sotg - D10 light carrier, as D16 (same sequences, rule)
D17_GATES = {"G-0038": D16_GATES["G-0035"], "G-0039": D16_GATES["G-0036"], "G-0040": D16_GATES["G-0037"]}


# D18 (research/gates/G-0041.toml, G-0042.toml, G-0044.toml): lights stride12 vs LK stride8, 7 MOT17 train
# sequences; proxy-d18 on dev (OC-143, OC-144)
D18_GATES = {"G-0041": ("HOTA", BAD), "G-0042": ("IDSW", BAD_HI)}
D18_TIME_GATE = "G-0044"
D18_CACHE_MS = Path("results/d18_mot17_cache_ms.csv")
D18_DEV_DETS = Path("runs/dets/sportsmot_train")
D18_DEV_LIGHT = Path("runs/dets_light/sportsmot_train")


def _timing_light_frames(path):
    """{(schedule, phase, seq): light_frames} from `path`.timing.json; None if unreadable. A job
    without an integer light_frames is left out; a duplicated key is left out too."""
    try:
        with open(str(path) + ".timing.json") as fh:
            jobs = json.load(fh)["jobs"]
        out: dict = {}
        dup = set()
        for j in jobs:
            k = (j["schedule"], j["phase"], j["seq"])
            lf = j.get("light_frames")
            if k in out or k in dup:
                out.pop(k, None)
                dup.add(k)
            elif isinstance(lf, int) and not isinstance(lf, bool):
                out[k] = lf
        return out
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


def _time_by_seq(path, schedule: str, k: int, ms, light: dict | None):
    """{seq: mean over the k phases of (calls * E + light_frames * L) / frames} for the rows of
    `schedule`; ms = {seq: (E, L)}; light = {(schedule, phase, seq): light_frames} or None (no light
    frames, 0). None if the file is invalid, a sequence has no ms entry, or a light job is missing."""
    calls = _hota_by_phase(path, schedule, k, "calls")
    frames = _hota_by_phase(path, schedule, k, "frames")
    if calls is None or frames is None:
        return None
    out = {}
    for q in calls:
        if q not in ms or not all(f > 0 for f in frames[q]):
            return None
        e, lt = ms[q]
        t = []
        for p in range(k):
            lf = 0
            if light is not None:
                if (schedule, p, q) not in light:
                    return None
                lf = light[(schedule, p, q)]
            t.append((calls[q][p] * e + lf * lt) / frames[q][p])
        out[q] = float(np.mean(t))
    return out


def _cache_ms_csv(path):
    """{seq: (expensive_ms, light_ms)} from results/d18_mot17_cache_ms.csv; None if unreadable or a
    value is not finite or a sequence is duplicated."""
    out: dict = {}
    try:
        with open(path, newline="") as fh:
            rd = csv.DictReader(fh)
            if not {"seq", "expensive_ms", "light_ms"} <= set(rd.fieldnames or []):
                return None
            for r in rd:
                e, lt = float(r["expensive_ms"]), float(r["light_ms"])
                if not (math.isfinite(e) and math.isfinite(lt)) or r["seq"] in out:
                    return None
                out[r["seq"]] = (e, lt)
    except (OSError, ValueError, TypeError, csv.Error):
        return None
    return out


def _cache_ms_dev(seqs, dets_dir, light_dir):
    """{seq: (E, L)}: per-sequence mean of ms_per_frame of the two cache files, frame 1 excluded."""
    out = {}
    try:
        for q in seqs:
            v = []
            for d in (dets_dir, light_dir):
                with np.load(Path(d) / f"{q}.npz") as z:
                    ms = np.asarray(z["ms_per_frame"], np.float64)[1:]
                if len(ms) == 0 or not np.all(np.isfinite(ms)):
                    return None
                v.append(float(np.mean(ms)))
            out[q] = (v[0], v[1])
    except (OSError, ValueError, KeyError):
        return None
    return out


def _d18_time_diffs(cand_path, base_path, ms):
    """Sorted seqs and d = C - B (detector ms per frame) per sequence; None if invalid. CAND = stride12
    rows with light frames from its timing file, BASE = stride8 rows (no light frames)."""
    light = _timing_light_frames(cand_path)
    if light is None or ms is None:
        return None
    c = _time_by_seq(cand_path, "stride12", 12, ms, light)
    b = _time_by_seq(base_path, "stride8", 8, ms, None)
    if c is None or b is None or set(c) != set(b):
        return None
    seqs = sorted(c)
    return seqs, np.array([c[q] - b[q] for q in seqs]), np.array([c[q] for q in seqs]), np.array([b[q] for q in seqs])


def proxy_d18(base_path, cand_path, dets_dir=None, light_dir=None) -> list:
    """[hota_ci_lower, idsw_mean, time_cand, time_base, time_diff, pin_ok] on dev: BASE stride8 rows
    (8 phases) vs CAND stride12 rows (12 phases) over exactly 45 sequences; HOTA bootstrap 2.5th
    percentile (seed 20261125); times in ms of detector time per frame, mean over sequences; sentinels
    on invalid files (so pin_ok False)."""
    h, i = BAD, BAD_HI
    got = _d10_diffs(cand_path, base_path, "HOTA")
    gi = _d10_diffs(cand_path, base_path, "IDSW")
    if got is not None and len(got[0]) == 45 and gi is not None and gi[0] == got[0]:
        h, i = _ci_lower(got[1], SEED_D16), float(np.mean(gi[1]))
    tc = tb = td = BAD_HI
    if got is not None and len(got[0]) == 45:
        ms = _cache_ms_dev(got[0], dets_dir or D18_DEV_DETS, light_dir or D18_DEV_LIGHT)
        t = _d18_time_diffs(cand_path, base_path, ms)
        if t is not None:
            tc, tb, td = float(np.mean(t[2])), float(np.mean(t[3])), float(np.mean(t[1]))
    return [h, i, tc, tb, td, bool(h > -1 and i <= 0 and td < 0)]


# D19 (research/gates/G-0045.toml, G-0046.toml): D10 stride12 vs LK stride4 on the 25 DanceTrack val
# sequences; G-0045 bootstrap 2.5th percentile of the HOTA differences (seed 20261125), G-0046 the IDSW mean
# The 25 sequence names of data/dancetrack/val (sorted), transcribed from the listing of that directory.
D19_SEQS = [f"dancetrack{n}" for n in (
    "0004", "0005", "0007", "0010", "0014", "0018", "0019", "0025", "0026", "0030", "0034", "0035", "0041",
    "0043", "0047", "0058", "0063", "0065", "0073", "0077", "0079", "0081", "0090", "0094", "0097")]
D19_GATES = {"G-0045": ("HOTA", BAD), "G-0046": ("IDSW", BAD_HI)}


def _d19_diffs(cand_path, base_path, col: str):
    """Sorted seqs and d = mean `col` of the 12 stride12 rows (cand) - mean of the 4 stride4 rows (base)
    per sequence; None if either file is invalid or the sequence sets differ."""
    t = _hota_by_phase(cand_path, "stride12", 12, col)
    b = _hota_by_phase(base_path, "stride4", 4, col)
    if t is None or b is None or set(t) != set(b):
        return None
    seqs = sorted(t)
    return seqs, np.array([np.mean(t[q]) - np.mean(b[q]) for q in seqs])


# D20 (research/gates/G-0047.toml, G-0048.toml): D10 stride12 vs LK stride8 on the 20 DanceTrack train2
# sequences; G-0047 bootstrap 2.5th percentile of the HOTA differences (seed 20261202), G-0048 the IDSW mean
SEED_D20 = 20261202
D20_SEQS = [f"dancetrack{n}" for n in (
    "0052", "0053", "0055", "0057", "0061", "0062", "0066", "0068", "0069", "0072", "0074", "0075", "0080",
    "0082", "0083", "0086", "0087", "0096", "0098", "0099")]
D20_GATES = {"G-0047": ("HOTA", BAD), "G-0048": ("IDSW", BAD_HI)}


# D21 (research/gates/G-0049.toml): live end-to-end ms per frame, d10_s12 - lk_s8, on the frames of the 20
# DanceTrack train2 sequences; upper bound (97.5th percentile) of 10000 bootstrap means, seed 20261203
SEED_D21 = 20261203
D21_SEQS = [f"dancetrack{n}" for n in (
    "0052", "0053", "0055", "0057", "0061", "0062", "0066", "0068", "0069", "0072", "0074", "0075", "0080",
    "0082", "0083", "0086", "0087", "0096", "0098", "0099")]
D21_ARMS = ("d10_s12", "lk_s8")


def _ci_upper(d: np.ndarray, seed: int) -> float:
    n = len(d)
    idx = np.random.default_rng(seed).integers(0, n, size=(10000, n))
    return float(np.percentile(d[idx].mean(axis=1), 97.5))


def g0049(path) -> float:
    """G-0049 value of one sdb.e2e_time CSV, or BAD_HI (see the module docstring)."""
    vals: dict = {}
    try:
        with open(path, newline="") as fh:
            rd = csv.DictReader(fh)
            if not {"seq", "arm", "repeat", "e2e_ms_per_frame"} <= set(rd.fieldnames or []):
                return BAD_HI
            for r in rd:
                if r["arm"] not in D21_ARMS:
                    continue   # other arms do not enter the value
                v = float(r["e2e_ms_per_frame"])
                if not math.isfinite(v):
                    return BAD_HI
                vals.setdefault(r["seq"], {}).setdefault(r["arm"], []).append((int(r["repeat"]), v))
    except (OSError, ValueError, TypeError, KeyError, csv.Error):
        return BAD_HI
    if sorted(vals) != D21_SEQS:
        return BAD_HI
    d = []
    for q in D21_SEQS:
        med = {}
        for arm in D21_ARMS:
            got = vals[q].get(arm, [])
            if sorted(rp for rp, _ in got) != [1, 2, 3]:
                return BAD_HI
            med[arm] = float(np.median([v for _, v in got]))
        d.append(med["d10_s12"] - med["lk_s8"])
    return _ci_upper(np.array(d), SEED_D21)


# D23 (research/gates/G-0050..G-0052.toml): RT-DETR at the pinned det_score on the 20 DanceTrack train2
# sequences; pin-d23 picks det_score on the 20 train1 sequences
SEED_D23 = 20261208
D23_SEQS = [f"dancetrack{n}" for n in (
    "0052", "0053", "0055", "0057", "0061", "0062", "0066", "0068", "0069", "0072", "0074", "0075", "0080",
    "0082", "0083", "0086", "0087", "0096", "0098", "0099")]
D23_TRAIN1_SEQS = [f"dancetrack{n}" for n in (
    "0001", "0002", "0006", "0008", "0012", "0015", "0016", "0020", "0023", "0024", "0027", "0029", "0032",
    "0033", "0037", "0039", "0044", "0045", "0049", "0051")]
D23_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)
D23_GATES = {"G-0050": BAD, "G-0051": BAD_HI, "G-0052": BAD}
D23_MANIFEST = Path(__file__).resolve().parents[1] / "data_manifest/d23_train2_rtdetr.sha256"
_D23_LINE = re.compile(r"([0-9a-f]{64})  runs/dets_rtdetr/train2/(dancetrack\d{4})\.npz")
D23_CARRIER = Path(__file__).resolve().parents[1] / "configs/d10_attempt01.json"
D23_LIGHT_MANIFEST = Path(__file__).resolve().parents[1] / "data_manifest/README.md"
_D23_LIGHT = re.compile(r"([0-9a-f]{64})  runs/dets_light/train2/(dancetrack\d{4})\.npz")


def _d23_manifest(path):
    """{seq: sha256} from the train2 RT-DETR manifest, or None unless it has exactly one well-formed
    line per D23_SEQS sequence and nothing else (blank lines aside)."""
    try:
        lines = [x for x in Path(path).read_text().splitlines() if x.strip()]
    except (OSError, UnicodeDecodeError):
        return None
    out = {}
    for x in lines:
        m = _D23_LINE.fullmatch(x)
        if m is None or m.group(2) in out:
            return None
        out[m.group(2)] = m.group(1)
    return out if sorted(out) == D23_SEQS else None


def _d23_light_manifest(path):
    """{seq: sha256} from the "<sha256>  runs/dets_light/train2/<seq>.npz" lines of the data README, or
    None unless there is exactly one such line per D23_SEQS sequence and no other (other lines ignored)."""
    try:
        lines = Path(path).read_text().splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    out = {}
    for x in lines:
        if "runs/dets_light/train2/" not in x:
            continue
        m = _D23_LIGHT.fullmatch(x.strip())
        if m is None or m.group(2) in out:
            return None
        out[m.group(2)] = m.group(1)
    return out if sorted(out) == D23_SEQS else None


def _d23_d10_meta_ok(cand_path, base_path, carrier, light_manifest) -> bool:
    """The D10 (CAND) meta names the D10 carrier config and the manifest light caches, and was made at
    the same git commit as the LK (BASE) meta."""
    c, b = _meta_of(cand_path), _meta_of(base_path)
    light = _d23_light_manifest(light_manifest)
    try:
        carrier_sha = hashlib.sha256(Path(carrier).read_bytes()).hexdigest()
    except OSError:
        return False
    if c is None or b is None or light is None:
        return False
    commit = c.get("git_commit")
    return (c.get("carrier_config_sha256") == carrier_sha and c.get("light_dets_sha256") == light
            and isinstance(commit, str) and commit != "" and b.get("git_commit") == commit)


def _meta_of(csv_path):
    """The run meta written next to a run_schedules CSV, or None."""
    try:
        m = json.loads(Path(str(csv_path) + ".meta.json").read_text())
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    return m if isinstance(m, dict) else None


def _d23_meta_ok(csv_path, tracker: str, det_score, man: dict) -> bool:
    m = _meta_of(csv_path)
    if m is None or det_score is None:
        return False
    ds = m.get("det_score")
    return (m.get("tracker") == tracker and isinstance(ds, (int, float)) and not isinstance(ds, bool)
            and float(ds) == float(det_score) and m.get("dets_sha256") == man)


def d23_gate(mode: str, paths, det_score, manifest=None, carrier=None, light_manifest=None) -> float:
    """G-0050 / G-0051 (CAND BASE) or G-0052 (LKFILE) value, or the mode's sentinel. manifest, carrier,
    light_manifest default to D23_MANIFEST, D23_CARRIER, D23_LIGHT_MANIFEST."""
    bad = D23_GATES[mode]
    man = _d23_manifest(D23_MANIFEST if manifest is None else manifest)
    if man is None:
        return bad
    arms = (("light", "lk") if mode != "G-0052" else ("lk",))
    if len(paths) != len(arms) or not all(_d23_meta_ok(p, t, det_score, man) for p, t in zip(paths, arms)):
        return bad
    if mode == "G-0052":
        a = _hota_by_phase(paths[0], "stride8", 8)
        b = _hota_by_phase(paths[0], "stride12", 12)
        if a is None or b is None or sorted(a) != D23_SEQS or sorted(b) != D23_SEQS:
            return bad
        return _ci_lower(np.array([np.mean(a[q]) - np.mean(b[q]) for q in D23_SEQS]), SEED_D23)
    if not _d23_d10_meta_ok(paths[0], paths[1], D23_CARRIER if carrier is None else carrier,
                            D23_LIGHT_MANIFEST if light_manifest is None else light_manifest):
        return bad
    got = _d10_diffs(paths[0], paths[1], "HOTA" if mode == "G-0050" else "IDSW")
    if got is None or got[0] != D23_SEQS:
        return bad
    return _ci_lower(got[1], SEED_D23) if mode == "G-0050" else float(np.mean(got[1]))


# D24 (research/gates/G-0053..G-0055.toml): G-0050..G-0052 copied with their own constants: the 40
# PersonPath22 videos of data_manifest/d24_pp22_videos.txt (D24_SEQS, sorted), seed 20261209, the pp22 RT-DETR
# and light manifests, and every meta's eval_frames_sha256 = the committed keyframes.json sha256.
SEED_D24 = 20261209
D24_SEQS = sorted([
    "uid_vid_00074",
    "uid_vid_00097",
    "uid_vid_00161",
    "uid_vid_00195",
    "uid_vid_00071",
    "uid_vid_00223",
    "uid_vid_00222",
    "uid_vid_00215",
    "uid_vid_00085",
    "uid_vid_00006",
    "uid_vid_00062",
    "uid_vid_00050",
    "uid_vid_00221",
    "uid_vid_00059",
    "uid_vid_00064",
    "uid_vid_00040",
    "uid_vid_00068",
    "uid_vid_00047",
    "uid_vid_00164",
    "uid_vid_00011",
    "uid_vid_00228",
    "uid_vid_00201",
    "uid_vid_00155",
    "uid_vid_00167",
    "uid_vid_00065",
    "uid_vid_00159",
    "uid_vid_00070",
    "uid_vid_00226",
    "uid_vid_00163",
    "uid_vid_00038",
    "uid_vid_00170",
    "uid_vid_00028",
    "uid_vid_00025",
    "uid_vid_00055",
    "uid_vid_00098",
    "uid_vid_00079",
    "uid_vid_00009",
    "uid_vid_00014",
    "uid_vid_00044",
    "uid_vid_00002",
])
D24_GATES = {"G-0053": BAD, "G-0054": BAD_HI, "G-0055": BAD}
D24_MANIFEST = Path(__file__).resolve().parents[1] / "data_manifest/d24_pp22_rtdetr.sha256"
_D24_LINE = re.compile(r"([0-9a-f]{64})  runs/dets_rtdetr/pp22/(uid_vid_\d{5})\.npz")
D24_LIGHT_MANIFEST = Path(__file__).resolve().parents[1] / "data_manifest/d24_pp22_light.sha256"
_D24_LIGHT = re.compile(r"([0-9a-f]{64})  runs/dets_light/pp22/(uid_vid_\d{5})\.npz")
D24_CARRIER = Path(__file__).resolve().parents[1] / "configs/d10_attempt01.json"
D24_KEYFRAMES_SHA256 = "bb3a1a9a070582c90d03b86039783a4b745edf0dec02866aedaa6c76ba535d68"
D24_DET_SCORE = 0.6   # the gate text's literal threshold; --det-score must name it


def _d24_manifest(path, line_re):
    """{uid: sha256} from a pp22 cache manifest, or None unless it has exactly one well-formed line per
    D24_SEQS uid and nothing else (blank lines aside)."""
    try:
        lines = [x for x in Path(path).read_text().splitlines() if x.strip()]
    except (OSError, UnicodeDecodeError):
        return None
    out = {}
    for x in lines:
        m = line_re.fullmatch(x)
        if m is None or m.group(2) in out:
            return None
        out[m.group(2)] = m.group(1)
    return out if sorted(out) == D24_SEQS else None


def _d24_meta_ok(csv_path, tracker: str, det_score, man: dict, kf_sha: str) -> bool:
    m = _meta_of(csv_path)
    if m is None or det_score is None:
        return False
    ds = m.get("det_score")
    return (m.get("tracker") == tracker and isinstance(ds, (int, float)) and not isinstance(ds, bool)
            and float(det_score) == D24_DET_SCORE and float(ds) == D24_DET_SCORE
            and m.get("dets_sha256") == man and m.get("eval_frames_sha256") == kf_sha)


def d24_gate(mode: str, paths, det_score, manifest=None, carrier=None, light_manifest=None,
             eval_frames_sha=None) -> float:
    """G-0053 / G-0054 (CAND BASE) or G-0055 (LKFILE) value, or the mode's sentinel. manifest, carrier,
    light_manifest, eval_frames_sha default to D24_MANIFEST, D24_CARRIER, D24_LIGHT_MANIFEST,
    D24_KEYFRAMES_SHA256."""
    bad = D24_GATES[mode]
    man = _d24_manifest(D24_MANIFEST if manifest is None else manifest, _D24_LINE)
    kf = D24_KEYFRAMES_SHA256 if eval_frames_sha is None else eval_frames_sha
    if man is None:
        return bad
    arms = (("light", "lk") if mode != "G-0055" else ("lk",))
    if len(paths) != len(arms) or not all(_d24_meta_ok(p, t, det_score, man, kf) for p, t in zip(paths, arms)):
        return bad
    if mode == "G-0055":
        a = _hota_by_phase(paths[0], "stride8", 8)
        b = _hota_by_phase(paths[0], "stride12", 12)
        if a is None or b is None or sorted(a) != D24_SEQS or sorted(b) != D24_SEQS:
            return bad
        return _ci_lower(np.array([np.mean(a[q]) - np.mean(b[q]) for q in D24_SEQS]), SEED_D24)
    light = _d24_manifest(D24_LIGHT_MANIFEST if light_manifest is None else light_manifest, _D24_LIGHT)
    c, b = _meta_of(paths[0]), _meta_of(paths[1])
    try:
        carrier_sha = hashlib.sha256(Path(D24_CARRIER if carrier is None else carrier).read_bytes()).hexdigest()
    except OSError:
        return bad
    commit = c.get("git_commit")
    if (light is None or c.get("carrier_config_sha256") != carrier_sha or c.get("light_dets_sha256") != light
            or not isinstance(commit, str) or commit == "" or b.get("git_commit") != commit):
        return bad
    got = _d10_diffs(paths[0], paths[1], "HOTA" if mode == "G-0053" else "IDSW")
    if got is None or got[0] != D24_SEQS:
        return bad
    return _ci_lower(got[1], SEED_D24) if mode == "G-0053" else float(np.mean(got[1]))


def pin_d23(paths):
    """([(t, mean HOTA of schedule every over the 20 train1 sequences)], pinned t), or (None, reason)."""
    if len(paths) != len(D23_THRESHOLDS):
        return None, f"pin-d23 takes {len(D23_THRESHOLDS)} CSVs (thresholds {D23_THRESHOLDS}), got {len(paths)}"
    means, dets = [], None
    for t, p in zip(D23_THRESHOLDS, paths):
        m = _meta_of(p)
        if m is None:
            return None, f"{p}: no readable {p}.meta.json"
        ds = m.get("det_score")
        if (not isinstance(ds, (int, float)) or isinstance(ds, bool) or float(ds) != t
                or m.get("tracker") != "lk"):
            return None, f"{p}: meta det_score {ds!r} / tracker {m.get('tracker')!r}, need {t!r} / 'lk'"
        if dets is None:
            dets = m.get("dets_sha256")
        if not isinstance(dets, dict) or sorted(dets) != D23_TRAIN1_SEQS or m.get("dets_sha256") != dets:
            return None, f"{p}: meta dets_sha256 not the train1 caches of the first CSV"
        h: dict = {}
        try:
            with open(p, newline="") as fh:
                rd = csv.DictReader(fh)
                if not {"schedule", "phase", "seq", "HOTA"} <= set(rd.fieldnames or []):
                    return None, f"{p}: missing columns"
                for r in rd:
                    v = float(r["HOTA"])
                    if r["schedule"] != "every" or int(r["phase"]) != -1 or r["seq"] in h or not math.isfinite(v):
                        return None, f"{p}: row {r['schedule']} {r['phase']} {r['seq']} not one finite every row"
                    h[r["seq"]] = v
        except (OSError, ValueError, TypeError, csv.Error) as e:
            return None, f"{p}: {e}"
        if sorted(h) != D23_TRAIN1_SEQS:
            return None, f"{p}: sequences are not the 20 train1 sequences"
        means.append((t, float(np.mean([h[q] for q in D23_TRAIN1_SEQS]))))
    best = means[0]
    for t, v in means[1:]:
        if v > best[1]:   # ties keep the lower threshold
            best = (t, v)
    return means, best[0]


# D25 (research/gates/G-0056..G-0058.toml): D10's light threshold pinned on the PersonPath22 dev videos (pin-d25),
# gated on 40 new videos against amodal (G-0056, G-0058) and visible (G-0057) key-frame boxes. Seed 20261210; the
# uids, GT shas and cache shas are read at evaluation from the committed d25 manifests.
SEED_D25 = 20261210
_ROOT = Path(__file__).resolve().parents[1]
D25_GATES = {"G-0056": BAD, "G-0057": BAD, "G-0058": BAD}
D25_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)
D25_CONFIGS = {0.3: _ROOT / "configs/d25_light03.json", 0.4: _ROOT / "configs/d25_light04.json",
               0.5: _ROOT / "configs/d10_attempt01.json", 0.6: _ROOT / "configs/d25_light06.json",
               0.7: _ROOT / "configs/d25_light07.json"}
D25_DET_SCORE = 0.6   # the gate text's literal RT-DETR threshold
D25_N_GATE = 40
D25_GATE_VIDEOS = _ROOT / "data_manifest/d25_pp22_gate_videos.txt"
D25_GATE_GT = _ROOT / "data_manifest/d25_pp22_gate_gt.sha256"
D25_MANIFEST = _ROOT / "data_manifest/d25_pp22_gate_rtdetr.sha256"
D25_LIGHT_MANIFEST = _ROOT / "data_manifest/d25_pp22_gate_light.sha256"
D25_DEV_VIDEOS = _ROOT / "data_manifest/d25_pp22_dev_videos.txt"
D25_DEV_GT = _ROOT / "data_manifest/d25_pp22_dev_gt.sha256"
D25_DEV_MANIFEST = _ROOT / "data_manifest/d25_pp22_dev_rtdetr.sha256"
D25_DEV_LIGHT_MANIFEST = _ROOT / "data_manifest/d25_pp22_dev_light.sha256"
_UID25 = r"uid_vid_\d{5}"


def _d25_videos(path, n=None):
    """Sorted uids of a videos list (one per line, blank lines aside), or None if unreadable, a line is not
    a uid, a uid repeats, the list is empty, or (n given) it does not hold exactly n uids."""
    try:
        lines = [x.strip() for x in Path(path).read_text().splitlines() if x.strip()]
    except (OSError, UnicodeDecodeError):
        return None
    if (not lines or len(set(lines)) != len(lines) or not all(re.fullmatch(_UID25, x) for x in lines)
            or (n is not None and len(lines) != n)):
        return None
    return sorted(lines)


def _d25_cache_manifest(path, kind: str, tree: str, seqs):
    """{uid: sha256} of "<sha256>  runs/<kind>/<tree>/<uid>.npz" lines, or None unless there is exactly one
    such line per uid of seqs and nothing else (blank lines aside)."""
    line_re = re.compile(rf"([0-9a-f]{{64}})  runs/{re.escape(kind)}/{re.escape(tree)}/({_UID25})\.npz")
    try:
        lines = [x for x in Path(path).read_text().splitlines() if x.strip()]
    except (OSError, UnicodeDecodeError):
        return None
    out = {}
    for x in lines:
        m = line_re.fullmatch(x)
        if m is None or m.group(2) in out:
            return None
        out[m.group(2)] = m.group(1)
    return out if sorted(out) == list(seqs) else None


def _d25_gt_manifest(path, data: str, seqs):
    """{"keyframes": sha, "kf": {uid: sha}, "kfv": {uid: sha}} from a d25 GT manifest (sha256sum lines for
    data/<data>/<uid>/gt/gt.txt, data/<data>/keyframes.json, data/<data>_kf/<uid>/gt/gt.txt,
    data/<data>_kfv/<uid>/gt/gt.txt and data/<data>_kfv/dropped.json), or None unless every line is one of
    these, no path repeats, the three per-uid kinds each cover exactly seqs, and keyframes.json and
    dropped.json have exactly one line each."""
    d = re.escape(data)
    kinds = {"full": re.compile(rf"([0-9a-f]{{64}})  data/{d}/({_UID25})/gt/gt\.txt"),
             "kf": re.compile(rf"([0-9a-f]{{64}})  data/{d}_kf/({_UID25})/gt/gt\.txt"),
             "kfv": re.compile(rf"([0-9a-f]{{64}})  data/{d}_kfv/({_UID25})/gt/gt\.txt"),
             "keyframes": re.compile(rf"([0-9a-f]{{64}})  data/{d}/(keyframes\.json)"),
             "dropped": re.compile(rf"([0-9a-f]{{64}})  data/{d}_kfv/(dropped\.json)")}
    try:
        lines = [x for x in Path(path).read_text().splitlines() if x.strip()]
    except (OSError, UnicodeDecodeError):
        return None
    got: dict = {k: {} for k in kinds}
    for x in lines:
        for k, r in kinds.items():
            m = r.fullmatch(x)
            if m is not None:
                if m.group(2) in got[k]:
                    return None
                got[k][m.group(2)] = m.group(1)
                break
        else:
            return None
    if (any(sorted(got[k]) != list(seqs) for k in ("full", "kf", "kfv"))
            or len(got["keyframes"]) != 1 or len(got["dropped"]) != 1):
        return None
    return {"keyframes": got["keyframes"]["keyframes.json"], "kf": got["kf"], "kfv": got["kfv"]}


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _d25_meta_ok(m, tracker: str, rt: dict, kf_sha: str, gt: dict, cfg_sha=None, light=None) -> bool:
    """One run meta: tracker, det_score 0.6, the RT-DETR manifest caches, the key frames and GT tree of the
    GT manifest, and (D10 arms) the named carrier config and the light manifest caches."""
    if m is None:
        return False
    ds = m.get("det_score")
    ok = (m.get("tracker") == tracker and _num(ds) and float(ds) == D25_DET_SCORE and m.get("dets_sha256") == rt
          and m.get("eval_frames_sha256") == kf_sha and m.get("eval_gt_sha256") == gt)
    if tracker == "light":
        ok = ok and m.get("carrier_config_sha256") == cfg_sha and m.get("light_dets_sha256") == light
    return bool(ok)


def _sha_or_none(path):
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def d25_gate(mode: str, paths, det_score, light_score, videos=None, gt_manifest=None, manifest=None,
             light_manifest=None, configs=None) -> float:
    """G-0056 / G-0057 (CAND BASE) or G-0058 (CAND REF) value, or -1e9. The inputs default to D25_GATE_VIDEOS,
    D25_GATE_GT, D25_MANIFEST, D25_LIGHT_MANIFEST, D25_CONFIGS."""
    seqs = _d25_videos(D25_GATE_VIDEOS if videos is None else videos, D25_N_GATE)
    if seqs is None or len(paths) != 2:
        return BAD
    if (not _num(det_score) or float(det_score) != D25_DET_SCORE or not _num(light_score)
            or float(light_score) not in D25_THRESHOLDS or (mode == "G-0058" and float(light_score) == 0.5)):
        return BAD
    gt = _d25_gt_manifest(D25_GATE_GT if gt_manifest is None else gt_manifest, "personpath22_d25", seqs)
    rt = _d25_cache_manifest(D25_MANIFEST if manifest is None else manifest, "dets_rtdetr", "pp22_d25", seqs)
    light = _d25_cache_manifest(D25_LIGHT_MANIFEST if light_manifest is None else light_manifest, "dets_light",
                                "pp22_d25", seqs)
    cfgs = D25_CONFIGS if configs is None else configs
    cand_cfg, ref_cfg = _sha_or_none(cfgs[float(light_score)]), _sha_or_none(cfgs[0.5])
    if gt is None or rt is None or light is None or cand_cfg is None or ref_cfg is None:
        return BAD
    tree = gt["kfv"] if mode == "G-0057" else gt["kf"]
    c, b = _meta_of(paths[0]), _meta_of(paths[1])
    if not _d25_meta_ok(c, "light", rt, gt["keyframes"], tree, cand_cfg, light):
        return BAD
    if not (_d25_meta_ok(b, "light", rt, gt["keyframes"], tree, ref_cfg, light) if mode == "G-0058"
            else _d25_meta_ok(b, "lk", rt, gt["keyframes"], tree)):
        return BAD
    commit = c.get("git_commit")
    if not isinstance(commit, str) or commit == "" or b.get("git_commit") != commit:
        return BAD
    if mode == "G-0058":
        a, r = _hota_by_phase(paths[0], "stride12", 12), _hota_by_phase(paths[1], "stride12", 12)
        if a is None or r is None or sorted(a) != seqs or sorted(r) != seqs:
            return BAD
        return _ci_lower(np.array([np.mean(a[q]) - np.mean(r[q]) for q in seqs]), SEED_D25)
    got = _d10_diffs(paths[0], paths[1], "HOTA")
    if got is None or got[0] != seqs:
        return BAD
    return _ci_lower(got[1], SEED_D25)


def pin_d25(paths, videos=None, gt_manifest=None, manifest=None, light_manifest=None, configs=None):
    """([(t, mean over dev uids of the 12-phase-mean D10 stride12 HOTA)], pinned t), or (None, reason). The pin
    is the highest mean; ties go to the threshold nearest 0.5, then to the lower one."""
    if len(paths) != len(D25_THRESHOLDS):
        return None, f"pin-d25 takes {len(D25_THRESHOLDS)} CSVs (thresholds {D25_THRESHOLDS}), got {len(paths)}"
    vp = D25_DEV_VIDEOS if videos is None else videos
    seqs = _d25_videos(vp)
    if seqs is None:
        return None, f"{vp}: not a list of distinct uids"
    gp = D25_DEV_GT if gt_manifest is None else gt_manifest
    gt = _d25_gt_manifest(gp, "personpath22_d25dev", seqs)
    if gt is None:
        return None, f"{gp}: not the dev GT manifest of the {len(seqs)} dev uids"
    rt = _d25_cache_manifest(D25_DEV_MANIFEST if manifest is None else manifest, "dets_rtdetr", "pp22_d25dev", seqs)
    light = _d25_cache_manifest(D25_DEV_LIGHT_MANIFEST if light_manifest is None else light_manifest, "dets_light",
                                "pp22_d25dev", seqs)
    if rt is None or light is None:
        return None, "the dev RT-DETR or light cache manifest is missing or not the dev uids"
    cfgs = D25_CONFIGS if configs is None else configs
    means, commits = [], set()
    for t, p in zip(D25_THRESHOLDS, paths):
        m = _meta_of(p)
        if not _d25_meta_ok(m, "light", rt, gt["keyframes"], gt["kf"], _sha_or_none(cfgs[t]), light):
            return None, (f"{p}: meta is not a light-carrier run at det_score 0.6 with the config of {t!r}, the dev "
                          "caches and the dev key-frame (amodal) GT")
        commits.add(m.get("git_commit"))
        h = _hota_by_phase(p, "stride12", 12)
        if h is None or sorted(h) != seqs:
            return None, f"{p}: not 12 finite stride12 phases for exactly the {len(seqs)} dev uids"
        means.append((t, float(np.mean([np.mean(h[q]) for q in seqs]))))
    if len(commits) != 1 or not isinstance(next(iter(commits)), str) or next(iter(commits)) == "":
        return None, "the five metas do not name one non-empty git_commit"
    top = max(v for _, v in means)
    pin = min((t for t, v in means if v == top), key=lambda t: (round(abs(t - 0.5), 9), t))
    return means, pin


# D26 (MOTSynth, research/gates/G-0059..G-0061.toml): G-0053..G-0055 with their own constants: seed 20261218, the 40
# MOTSynth sequences of data_manifest/d26_motsynth_videos.txt read at evaluation (name order), every frame scored
# (keyframes.json = all 900 frames of each seq), and every meta's eval_frames_sha256 / eval_gt_sha256 = the keyframes.json
# and gt.txt lines of the committed GT manifest.
SEED_D26 = 20261218
D26_GATES = {"G-0059": BAD, "G-0060": BAD_HI, "G-0061": BAD}
D26_DET_SCORE = 0.6   # the gate text's literal RT-DETR threshold
D26_N = 40
D26_DATA = "data/motsynth"
D26_VIDEOS = _ROOT / "data_manifest/d26_motsynth_videos.txt"
D26_GT = _ROOT / "data_manifest/d26_motsynth_gt.sha256"
D26_MANIFEST = _ROOT / "data_manifest/d26_motsynth_rtdetr.sha256"
D26_LIGHT_MANIFEST = _ROOT / "data_manifest/d26_motsynth_light.sha256"
D26_CARRIER = _ROOT / "configs/d10_attempt01.json"
_SEQ26 = r"ms\d{3}"


def _d26_videos(path, n=D26_N):
    """Sorted seq names of a MOTSynth videos list (one ms<NNN> per line, blank lines aside), or None if unreadable,
    a line is not ms<NNN>, a name repeats, the list is empty, or (n not None) it does not hold exactly n names."""
    try:
        lines = [x.strip() for x in Path(path).read_text().splitlines() if x.strip()]
    except (OSError, UnicodeDecodeError):
        return None
    if (not lines or len(set(lines)) != len(lines) or not all(re.fullmatch(_SEQ26, x) for x in lines)
            or (n is not None and len(lines) != n)):
        return None
    return sorted(lines)


def _d26_gt_manifest(path, seqs, data: str = D26_DATA):
    """{"keyframes": sha, "gt": {seq: sha}} from sha256sum lines "<sha256>  <data>/<seq>/gt/gt.txt" and
    "<sha256>  <data>/keyframes.json", or None unless every line (blank lines aside) is one of these, the gt
    lines are exactly one per seq of seqs and there is exactly one keyframes.json line."""
    d = re.escape(data)
    gt_re = re.compile(rf"([0-9a-f]{{64}})  {d}/({_SEQ26})/gt/gt\.txt")
    kf_re = re.compile(rf"([0-9a-f]{{64}})  {d}/keyframes\.json")
    try:
        lines = [x for x in Path(path).read_text().splitlines() if x.strip()]
    except (OSError, UnicodeDecodeError):
        return None
    gt, kf = {}, []
    for x in lines:
        m = gt_re.fullmatch(x)
        if m is not None:
            if m.group(2) in gt:
                return None
            gt[m.group(2)] = m.group(1)
            continue
        m = kf_re.fullmatch(x)
        if m is None:
            return None
        kf.append(m.group(1))
    if sorted(gt) != list(seqs) or len(kf) != 1:
        return None
    return {"keyframes": kf[0], "gt": gt}


def _d26_cache_manifest(path, kind: str, seqs):
    """{seq: sha256} of "<sha256>  runs/<kind>/motsynth/<seq>.npz" lines, or None unless there is exactly one such
    line per seq of seqs and nothing else (blank lines aside)."""
    line_re = re.compile(rf"([0-9a-f]{{64}})  runs/{re.escape(kind)}/motsynth/({_SEQ26})\.npz")
    try:
        lines = [x for x in Path(path).read_text().splitlines() if x.strip()]
    except (OSError, UnicodeDecodeError):
        return None
    out = {}
    for x in lines:
        m = line_re.fullmatch(x)
        if m is None or m.group(2) in out:
            return None
        out[m.group(2)] = m.group(1)
    return out if sorted(out) == list(seqs) else None


def _d26_meta_ok(m, tracker: str, rt: dict, gt: dict, cfg_sha=None, light=None) -> bool:
    """One run meta: the arm's tracker, det_score 0.6, the RT-DETR manifest caches, the GT manifest's keyframes.json
    and gt.txt shas, a non-empty git_commit, and (D10 arm) the D10 carrier config and the light manifest caches."""
    if m is None:
        return False
    ds, commit = m.get("det_score"), m.get("git_commit")
    ok = (m.get("tracker") == tracker and _num(ds) and float(ds) == D26_DET_SCORE and m.get("dets_sha256") == rt
          and m.get("eval_frames_sha256") == gt["keyframes"] and m.get("eval_gt_sha256") == gt["gt"]
          and isinstance(commit, str) and commit != "")
    if tracker == "light":
        ok = ok and m.get("carrier_config_sha256") == cfg_sha and m.get("light_dets_sha256") == light
    return bool(ok)


def d26_gate(mode: str, paths, det_score, videos=None, gt_manifest=None, manifest=None,
             light_manifest=None) -> float:
    """G-0059 / G-0060 (CAND BASE) or G-0061 (LKFILE) value, or the mode's sentinel. The inputs default to
    D26_VIDEOS, D26_GT, D26_MANIFEST, D26_LIGHT_MANIFEST (read at evaluation); the carrier is D26_CARRIER."""
    bad = D26_GATES[mode]
    arms = ("light", "lk") if mode != "G-0061" else ("lk",)
    if len(paths) != len(arms) or not _num(det_score) or float(det_score) != D26_DET_SCORE:
        return bad
    seqs = _d26_videos(D26_VIDEOS if videos is None else videos, D26_N)
    if seqs is None:
        return bad
    gt = _d26_gt_manifest(D26_GT if gt_manifest is None else gt_manifest, seqs)
    rt = _d26_cache_manifest(D26_MANIFEST if manifest is None else manifest, "dets_rtdetr", seqs)
    if gt is None or rt is None:
        return bad
    if mode == "G-0061":
        if not _d26_meta_ok(_meta_of(paths[0]), "lk", rt, gt):
            return bad
        a = _hota_by_phase(paths[0], "stride8", 8)
        b = _hota_by_phase(paths[0], "stride12", 12)
        if a is None or b is None or sorted(a) != seqs or sorted(b) != seqs:
            return bad
        return _ci_lower(np.array([np.mean(a[q]) - np.mean(b[q]) for q in seqs]), SEED_D26)
    light = _d26_cache_manifest(D26_LIGHT_MANIFEST if light_manifest is None else light_manifest, "dets_light", seqs)
    cfg = _sha_or_none(D26_CARRIER)
    c, b = _meta_of(paths[0]), _meta_of(paths[1])
    if (light is None or cfg is None or not _d26_meta_ok(c, "light", rt, gt, cfg, light)
            or not _d26_meta_ok(b, "lk", rt, gt) or b.get("git_commit") != c.get("git_commit")):
        return bad
    got = _d10_diffs(paths[0], paths[1], "HOTA" if mode == "G-0059" else "IDSW")
    if got is None or got[0] != seqs:
        return bad
    return _ci_lower(got[1], SEED_D26) if mode == "G-0059" else float(np.mean(got[1]))


# D27 (Caltech, research/gates/G-0062..G-0064.toml): G-0053..G-0055 with their own constants: seed 20261223, the 40
# Caltech sequences of data_manifest/d27_caltech_videos.txt read at evaluation (name order), every frame scored
# (keyframes.json = all 900 frames of each seq), and every meta's eval_frames_sha256 / eval_gt_sha256 = the keyframes.json
# and gt.txt lines of the committed GT manifest.
SEED_D27 = 20261223
D27_GATES = {"G-0062": BAD, "G-0063": BAD_HI, "G-0064": BAD}
D27_DET_SCORE = 0.6   # the gate text's literal RT-DETR threshold
D27_N = 40
D27_DATA = "data/caltech"
D27_VIDEOS = _ROOT / "data_manifest/d27_caltech_videos.txt"
D27_GT = _ROOT / "data_manifest/d27_caltech_gt.sha256"
D27_MANIFEST = _ROOT / "data_manifest/d27_caltech_rtdetr.sha256"
D27_LIGHT_MANIFEST = _ROOT / "data_manifest/d27_caltech_light.sha256"
D27_CARRIER = _ROOT / "configs/d10_attempt01.json"
_SEQ27 = r"c\d{2}_V\d{3}"


def _d27_videos(path, n=D27_N):
    """Sorted seq names of a Caltech videos list (one c<NN>_V<NNN> per line, blank lines aside), or None if unreadable,
    a line is not c<NN>_V<NNN>, a name repeats, the list is empty, or (n not None) it does not hold exactly n names."""
    try:
        lines = [x.strip() for x in Path(path).read_text().splitlines() if x.strip()]
    except (OSError, UnicodeDecodeError):
        return None
    if (not lines or len(set(lines)) != len(lines) or not all(re.fullmatch(_SEQ27, x) for x in lines)
            or (n is not None and len(lines) != n)):
        return None
    return sorted(lines)


def _d27_gt_manifest(path, seqs, data: str = D27_DATA):
    """{"keyframes": sha, "gt": {seq: sha}} from sha256sum lines "<sha256>  <data>/<seq>/gt/gt.txt" and
    "<sha256>  <data>/keyframes.json", or None unless every line (blank lines aside) is one of these, the gt
    lines are exactly one per seq of seqs and there is exactly one keyframes.json line."""
    d = re.escape(data)
    gt_re = re.compile(rf"([0-9a-f]{{64}})  {d}/({_SEQ27})/gt/gt\.txt")
    kf_re = re.compile(rf"([0-9a-f]{{64}})  {d}/keyframes\.json")
    try:
        lines = [x for x in Path(path).read_text().splitlines() if x.strip()]
    except (OSError, UnicodeDecodeError):
        return None
    gt, kf = {}, []
    for x in lines:
        m = gt_re.fullmatch(x)
        if m is not None:
            if m.group(2) in gt:
                return None
            gt[m.group(2)] = m.group(1)
            continue
        m = kf_re.fullmatch(x)
        if m is None:
            return None
        kf.append(m.group(1))
    if sorted(gt) != list(seqs) or len(kf) != 1:
        return None
    return {"keyframes": kf[0], "gt": gt}


def _d27_cache_manifest(path, kind: str, seqs):
    """{seq: sha256} of "<sha256>  runs/<kind>/caltech/<seq>.npz" lines, or None unless there is exactly one such
    line per seq of seqs and nothing else (blank lines aside)."""
    line_re = re.compile(rf"([0-9a-f]{{64}})  runs/{re.escape(kind)}/caltech/({_SEQ27})\.npz")
    try:
        lines = [x for x in Path(path).read_text().splitlines() if x.strip()]
    except (OSError, UnicodeDecodeError):
        return None
    out = {}
    for x in lines:
        m = line_re.fullmatch(x)
        if m is None or m.group(2) in out:
            return None
        out[m.group(2)] = m.group(1)
    return out if sorted(out) == list(seqs) else None


def _d27_meta_ok(m, tracker: str, rt: dict, gt: dict, cfg_sha=None, light=None) -> bool:
    """One run meta: the arm's tracker, det_score 0.6, the RT-DETR manifest caches, the GT manifest's keyframes.json
    and gt.txt shas, a non-empty git_commit, and (D10 arm) the D10 carrier config and the light manifest caches."""
    if m is None:
        return False
    ds, commit = m.get("det_score"), m.get("git_commit")
    ok = (m.get("tracker") == tracker and _num(ds) and float(ds) == D27_DET_SCORE and m.get("dets_sha256") == rt
          and m.get("eval_frames_sha256") == gt["keyframes"] and m.get("eval_gt_sha256") == gt["gt"]
          and isinstance(commit, str) and commit != "")
    if tracker == "light":
        ok = ok and m.get("carrier_config_sha256") == cfg_sha and m.get("light_dets_sha256") == light
    return bool(ok)


def d27_gate(mode: str, paths, det_score, videos=None, gt_manifest=None, manifest=None,
             light_manifest=None) -> float:
    """G-0062 / G-0063 (CAND BASE) or G-0064 (LKFILE) value, or the mode's sentinel. The inputs default to
    D27_VIDEOS, D27_GT, D27_MANIFEST, D27_LIGHT_MANIFEST (read at evaluation); the carrier is D27_CARRIER."""
    bad = D27_GATES[mode]
    arms = ("light", "lk") if mode != "G-0064" else ("lk",)
    if len(paths) != len(arms) or not _num(det_score) or float(det_score) != D27_DET_SCORE:
        return bad
    seqs = _d27_videos(D27_VIDEOS if videos is None else videos, D27_N)
    if seqs is None:
        return bad
    gt = _d27_gt_manifest(D27_GT if gt_manifest is None else gt_manifest, seqs)
    rt = _d27_cache_manifest(D27_MANIFEST if manifest is None else manifest, "dets_rtdetr", seqs)
    if gt is None or rt is None:
        return bad
    if mode == "G-0064":
        if not _d27_meta_ok(_meta_of(paths[0]), "lk", rt, gt):
            return bad
        a = _hota_by_phase(paths[0], "stride8", 8)
        b = _hota_by_phase(paths[0], "stride12", 12)
        if a is None or b is None or sorted(a) != seqs or sorted(b) != seqs:
            return bad
        return _ci_lower(np.array([np.mean(a[q]) - np.mean(b[q]) for q in seqs]), SEED_D27)
    light = _d27_cache_manifest(D27_LIGHT_MANIFEST if light_manifest is None else light_manifest, "dets_light", seqs)
    cfg = _sha_or_none(D27_CARRIER)
    c, b = _meta_of(paths[0]), _meta_of(paths[1])
    if (light is None or cfg is None or not _d27_meta_ok(c, "light", rt, gt, cfg, light)
            or not _d27_meta_ok(b, "lk", rt, gt) or b.get("git_commit") != c.get("git_commit")):
        return bad
    got = _d10_diffs(paths[0], paths[1], "HOTA" if mode == "G-0062" else "IDSW")
    if got is None or got[0] != seqs:
        return bad
    return _ci_lower(got[1], SEED_D27) if mode == "G-0062" else float(np.mean(got[1]))


def compute(mode: str, paths, cache_ms=None, det_score=None, manifest=None, carrier=None,
            light_manifest=None, eval_frames_sha=None, light_score=None, videos=None, gt_manifest=None,
            configs=None) -> list[float]:
    """Values for MODE: one float for gates and proxy-s8; two for proxy (every margin, rel gain)
    and proxy-d8 (mean diff, CI lower bound); proxy-d15, proxy-d16: three floats and pin_ok."""
    if mode in D18_GATES or mode == D18_TIME_GATE or mode == "proxy-d18":
        if len(paths) != 2:
            raise ValueError(f"{mode} needs two CSVs")
        if mode == "proxy-d18":
            return proxy_d18(paths[0], paths[1])
        if mode == D18_TIME_GATE:
            got = _d18_time_diffs(paths[0], paths[1], _cache_ms_csv(cache_ms or D18_CACHE_MS))
            if got is None or got[0] != D16_SEQS:
                return [BAD_HI]
            return [float(np.mean(got[1]))]
        col, bad = D18_GATES[mode]
        got = _d10_diffs(paths[0], paths[1], col)
        if got is None or got[0] != D16_SEQS:
            return [bad]
        return [float(np.mean(got[1]))]
    if mode in D27_GATES:
        return [d27_gate(mode, paths, det_score, videos, gt_manifest, manifest, light_manifest)]
    if mode in D26_GATES:
        return [d26_gate(mode, paths, det_score, videos, gt_manifest, manifest, light_manifest)]
    if mode in D25_GATES:
        return [d25_gate(mode, paths, det_score, light_score, videos, gt_manifest, manifest, light_manifest, configs)]
    if mode in D24_GATES:
        return [d24_gate(mode, paths, det_score, manifest, carrier, light_manifest, eval_frames_sha)]
    if mode in D23_GATES:
        return [d23_gate(mode, paths, det_score, manifest, carrier, light_manifest)]
    if mode == "G-0049":
        if len(paths) != 1:
            raise ValueError(f"{mode} needs one CSV")
        return [g0049(paths[0])]
    if mode in D20_GATES:
        if len(paths) != 2:
            raise ValueError(f"{mode} needs two CSVs")
        col, bad = D20_GATES[mode]
        got = _d10_diffs(paths[0], paths[1], col)
        if got is None or got[0] != D20_SEQS:
            return [bad]
        return [_ci_lower(got[1], SEED_D20) if mode == "G-0047" else float(np.mean(got[1]))]
    if mode in D19_GATES:
        if len(paths) != 2:
            raise ValueError(f"{mode} needs two CSVs")
        col, bad = D19_GATES[mode]
        got = _d19_diffs(paths[0], paths[1], col)
        if got is None or got[0] != D19_SEQS:
            return [bad]
        return [_ci_lower(got[1], SEED_D16) if mode == "G-0045" else float(np.mean(got[1]))]
    if mode in D16_GATES or mode in D17_GATES:
        if len(paths) != 2:
            raise ValueError(f"{mode} needs two CSVs")
        col, bad = (D16_GATES | D17_GATES)[mode]
        got = _d14_diffs(paths[0], paths[1], col)
        if got is None or got[0] != D16_SEQS:
            return [bad]
        return [float(np.mean(got[1]))]
    if mode == "proxy-d16":
        if len(paths) != 2:
            raise ValueError(f"{mode} needs two CSVs")
        return proxy_d16(paths[0], paths[1])
    if mode in D15_GATES:
        if len(paths) != 2:
            raise ValueError(f"{mode} needs two CSVs")
        col, bad = D15_GATES[mode]
        got = _d14_diffs(paths[0], paths[1], col)
        if got is None or len(got[0]) != 45:
            return [bad]
        return [_ci_lower(got[1], SEED_D15) if mode == "G-0032" else float(np.mean(got[1]))]
    if mode == "proxy-d15":
        if len(paths) != 2:
            raise ValueError(f"{mode} needs two CSVs")
        return proxy_d15(paths[0], paths[1])
    if mode in D14_GATES:
        if len(paths) != 2:
            raise ValueError(f"{mode} needs two CSVs")
        col, bad = D14_GATES[mode]
        got = _d14_diffs(paths[0], paths[1], col)
        if got is None or len(got[0]) != 45:
            return [bad]
        return [_ci_lower(got[1], SEED_D14) if mode == "G-0029" else float(np.mean(got[1]))]
    if mode in ("G-0020", "G-0021", "G-0022", "G-0023", "G-0024", "G-0025",
                "G-0026", "G-0027", "G-0028", "proxy-d11"):
        if len(paths) != 2:
            raise ValueError(f"{mode} needs two CSVs")
        if mode == "proxy-d11":
            got = proxy_d11(paths[0], paths[1])
            return [BAD] * 5 if got is None else list(got[:3]) + list(got[4:6])
        col, bad = D11_GATES[mode]
        got = _d10_diffs(paths[0], paths[1], col)
        if got is None or len(got[0]) != 45:
            return [bad]
        return [_ci_lower(got[1], SEED_D11) if mode in ("G-0020", "G-0023", "G-0026") else float(np.mean(got[1]))]
    if mode in ("G-0018", "G-0019", "proxy-d10"):
        if len(paths) != 2:
            raise ValueError(f"{mode} needs two CSVs")
        if mode == "proxy-d10":
            got = proxy_d10(paths[0], paths[1])
            return [BAD] * 4 if got is None else list(got[:3]) + [got[4]]
        got = _d10_diffs(paths[0], paths[1], "HOTA" if mode == "G-0018" else "IDSW")
        if got is None or len(got[0]) != 45:
            return [BAD if mode == "G-0018" else BAD_HI]
        return [_ci_lower(got[1], SEED_D10) if mode == "G-0018" else float(np.mean(got[1]))]
    if mode in ("G-0016", "G-0017", "proxy-d8"):
        if len(paths) != 2:
            raise ValueError(f"{mode} needs two CSVs")
        att, base = (paths[0], paths[1]) if mode != "proxy-d8" else (paths[1], paths[0])
        got = _d8_diffs(att, base)
        if got is None or (mode != "proxy-d8" and len(got[0]) != N_SEQ):
            return [BAD] * (2 if mode == "proxy-d8" else 1)
        d = got[1]
        return [_ci_lower(d)] if mode != "proxy-d8" else [float(np.mean(d)), _ci_lower(d)]
    if mode in ("G-0013", "G-0014", "G-0015", "proxy-s8"):
        data = _per_seq_s8(_load(paths, S8_STRIDES))
        if data is None or (mode != "proxy-s8" and len(data[0]) != N_SEQ):
            return [BAD]
        seqs, S8, T = data
        if mode == "proxy-s8":
            return [float(np.mean(T) - np.mean(S8))]
        d = T - S8
        idx = np.random.default_rng(SEED_D5).integers(0, N_SEQ, size=(10000, N_SEQ))
        return [float(np.percentile(d[idx].mean(axis=1), 2.5))]
    n_out = 2 if mode == "proxy" else 1
    data = _per_seq(_load(paths))
    if data is None or (mode != "proxy" and len(data[0]) != N_SEQ):
        return [BAD] * n_out
    seqs, E, S, T = data
    if mode == "G-0001":
        return [float((np.mean(T) - np.mean(S)) / np.mean(S))]
    if mode == "G-0002":
        return [float(np.mean(T) - np.mean(E))]
    if mode == "G-0003":
        d = T - S  # seqs sorted ascending by name
        idx = np.random.default_rng(SEED).integers(0, N_SEQ, size=(10000, N_SEQ))
        m = d[idx].mean(axis=1)
        return [float(np.percentile(m, 2.5))]
    if mode == "proxy":
        return [float(np.mean(T) - np.mean(E)),
                float((np.mean(T) - np.mean(S)) / np.mean(S))]
    raise ValueError(mode)


def validity_violations(paths, sha, expect_seqs=None, budget: int = 16) -> list[str]:
    """List of violation messages over the concatenated rows; [] if valid."""
    out: list[str] = []
    rows = []
    try:
        for p in paths:
            with open(p, newline="") as fh:
                rd = csv.DictReader(fh)
                need = {"schedule", "phase", "seq", "calls", "frames", "config_sha256"}
                if not need <= set(rd.fieldnames or []):
                    return [f"{p}: missing columns {sorted(need - set(rd.fieldnames or []))}"]
                rows += [dict(r, _n=str(p)) for r in rd]
    except (OSError, csv.Error) as e:
        return [f"unreadable: {e}"]
    frames: dict = {}
    seen: dict = {}
    trig_shas = set()
    for r in rows:
        seq, sch = r["seq"], r["schedule"]
        try:
            fr, calls, ph = int(r["frames"]), int(r["calls"]), int(r["phase"])
        except ValueError:
            out.append(f"non-integer frames/calls/phase in row {sch} {r['phase']} {seq}")
            continue
        frames.setdefault(seq, set()).add(fr)
        key = (sch, ph, seq)
        seen[key] = seen.get(key, 0) + 1
        if sch == "trigger":
            cap = 1 + (fr - 1) // budget
            if calls > cap:
                out.append(f"cap: trigger {seq} calls {calls} > {cap} (frames {fr})")
            trig_shas.add(r["config_sha256"])
        elif r["config_sha256"] != "":
            out.append(f"sha: {sch} row {ph} {seq} has non-empty config_sha256")
    for seq in sorted(frames):
        if len(frames[seq]) > 1:
            out.append(f"frames differ within {seq}: {sorted(frames[seq])}")
    if trig_shas != {sha}:
        out.append(f"sha: trigger config_sha256 values {sorted(trig_shas)} != expected {sha!r}")
    if expect_seqs is not None and set(frames) != set(expect_seqs):
        out.append(f"sequences: got {sorted(frames)}, expected {sorted(set(expect_seqs))}")
    for key, n in sorted(seen.items()):
        if n > 1:
            out.append(f"duplicate rows x{n}: schedule={key[0]} phase={key[1]} seq={key[2]}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["G-0001", "G-0002", "G-0003", "G-0013", "G-0014", "G-0015", "G-0016", "G-0017",
                                    "G-0018", "G-0019", "proxy-d10", "G-0020", "G-0021", "G-0022",
                                    "G-0023", "G-0024", "G-0025", "G-0026", "G-0027", "G-0028",
                                    "G-0029", "G-0030", "G-0031", "G-0032", "G-0033", "G-0034",
                                    "G-0035", "G-0036", "G-0037", "G-0038", "G-0039", "G-0040",
                                    "G-0041", "G-0042", "G-0044", "G-0045", "G-0046", "G-0047", "G-0048", "G-0049", "proxy-d18",
                                    "G-0050", "G-0051", "G-0052", "pin-d23", "G-0053", "G-0054", "G-0055",
                                    "pin-d25", "G-0056", "G-0057", "G-0058", "G-0059", "G-0060", "G-0061",
                                    "G-0062", "G-0063", "G-0064",
                                    "proxy-d11", "proxy-d15", "proxy-d16", "proxy", "proxy-s8", "proxy-d8", "validity"])
    ap.add_argument("csv", nargs="+", type=Path,
                    help="G-0001..G-0015 and G-0049: exactly one CSV; G-0016..G-0048 gate modes and proxy-d8 .. "
                         "proxy-d18: exactly two CSVs, in the order the module docstring gives; "
                         "proxy/proxy-s8/validity: one or more, concatenated")
    ap.add_argument("--sha", help="validity: expected trigger config sha256")
    ap.add_argument("--budget", type=int, choices=[12, 16], default=16,
                    help="validity: trigger cap 1 + (frames - 1) // budget")
    ap.add_argument("--expect-seqs", nargs="+", help="validity: exact sequence set")
    ap.add_argument("--det-score", type=float,
                    help="G-0050..G-0064 only (required): the pinned RT-DETR threshold")
    ap.add_argument("--light-score", type=float,
                    help="G-0056..G-0058 only (required): D10's pinned light threshold, the gate text's literal")
    a = ap.parse_args(argv)
    if (a.mode in D23_GATES or a.mode in D24_GATES or a.mode in D25_GATES
            or a.mode in D26_GATES or a.mode in D27_GATES) != (a.det_score is not None):
        ap.error("--det-score is required for G-0050..G-0064 and only for them")
    if (a.mode in D25_GATES) != (a.light_score is not None):
        ap.error("--light-score is required for G-0056..G-0058 and only for them")
    if a.mode in D25_GATES:
        if a.det_score != D25_DET_SCORE:
            ap.error(f"{a.mode} is defined at --det-score {D25_DET_SCORE} (the gate text), got {a.det_score}")
        if a.light_score not in D25_THRESHOLDS:
            ap.error(f"--light-score must be one of {D25_THRESHOLDS}, got {a.light_score}")
        if a.mode == "G-0058" and a.light_score == 0.5:
            ap.error("G-0058 compares the pinned threshold with 0.5; at pin 0.5 it is withdrawn")
    if a.mode in D24_GATES and a.det_score != D24_DET_SCORE:
        ap.error(f"{a.mode} is defined at --det-score {D24_DET_SCORE} (the gate text), got {a.det_score}")
    if a.mode in D26_GATES and a.det_score != D26_DET_SCORE:
        ap.error(f"{a.mode} is defined at --det-score {D26_DET_SCORE} (the gate text), got {a.det_score}")
    if a.mode in D27_GATES and a.det_score != D27_DET_SCORE:
        ap.error(f"{a.mode} is defined at --det-score {D27_DET_SCORE} (the gate text), got {a.det_score}")
    if a.mode == "pin-d23":
        if len(a.csv) != len(D23_THRESHOLDS):
            ap.error(f"pin-d23 takes exactly {len(D23_THRESHOLDS)} CSVs, one per threshold {D23_THRESHOLDS}")
        means, pin = pin_d23(a.csv)
        if means is None:
            print(f"pin-d23: {pin}", file=sys.stderr)
            return 2
        for t, v in means:
            print(f"det_score={t!r} mean_hota={v!r}")
        print(f"pin={pin!r}")
        return 0
    if a.mode == "pin-d25":
        if len(a.csv) != len(D25_THRESHOLDS):
            ap.error(f"pin-d25 takes exactly {len(D25_THRESHOLDS)} CSVs, one per light threshold {D25_THRESHOLDS}")
        means, pin = pin_d25(a.csv)
        if means is None:
            print(f"pin-d25: {pin}", file=sys.stderr)
            return 2
        for t, v in means:
            print(f"light_score={t!r} mean_hota={v!r}")
        print(f"pin={pin!r}")
        return 0
    if a.mode in ("G-0016", "G-0017", "G-0018", "G-0019", "G-0020", "G-0021", "G-0022",
                  "G-0023", "G-0024", "G-0025", "G-0026", "G-0027", "G-0028",
                  "G-0029", "G-0030", "G-0031", "G-0032", "G-0033", "G-0034",
                  "G-0035", "G-0036", "G-0037", "G-0038", "G-0039", "G-0040",
                  "G-0041", "G-0042", "G-0044", "G-0045", "G-0046", "G-0047", "G-0048", "G-0050", "G-0051",
                  "G-0053", "G-0054", "G-0056", "G-0057", "G-0058", "G-0059", "G-0060", "G-0062", "G-0063", "proxy-d8", "proxy-d10", "proxy-d11", "proxy-d15", "proxy-d16", "proxy-d18"):
        if len(a.csv) != 2:
            ap.error(f"{a.mode} takes exactly two CSVs")
    elif a.mode.startswith("G-") and len(a.csv) != 1:
        ap.error(f"{a.mode} takes exactly one CSV")
    if a.mode == "validity":
        if a.sha is None:
            ap.error("validity requires --sha")
        v = validity_violations(a.csv, a.sha, a.expect_seqs, a.budget)
        if v:
            print("\n".join(v))
            return 1
        print("validity ok")
        return 0
    if a.sha is not None or a.expect_seqs is not None or a.budget != 16:
        ap.error("--sha/--expect-seqs/--budget are only for validity")
    if a.mode == "proxy-d10":
        got = proxy_d10(a.csv[0], a.csv[1])
        if got is None:
            print("proxy-d10: invalid file (rows, phases, non-finite) or the two files "
                  "do not have the same sequences (n >= 2)", file=sys.stderr)
            return 1
        print(f"proxy_d10_boot_lower {got[0]!r}")
        print(f"proxy_d10_t_lower {got[1]!r}")
        print(f"proxy_d10_loo_min_lower {got[2]!r} {got[3]}")
        print(f"proxy_d10_idsw_diff {got[4]!r}")
        print(f"pin_ok {got[5]}")
        return 0
    if a.mode == "proxy-d11":
        got = proxy_d11(a.csv[0], a.csv[1])
        if got is None:
            print("proxy-d11: invalid file (rows, phases, non-finite) or the two files "
                  "do not have the same sequences (n >= 2)", file=sys.stderr)
            return 1
        print(f"proxy_d11_boot_lower {got[0]!r}")
        print(f"proxy_d11_t_lower {got[1]!r}")
        print(f"proxy_d11_loo_min_lower {got[2]!r} {got[3]}")
        print(f"proxy_d11_idsw_diff {got[4]!r}")
        print(f"proxy_d11_mota_diff {got[5]!r}")
        print(f"pin_ok {got[6]}")
        return 0
    v = compute(a.mode, a.csv, det_score=a.det_score, light_score=a.light_score)
    if a.mode in ("proxy-d15", "proxy-d16"):
        print(f"hota_ci_lower {v[0]!r}")
        print(f"mota_mean {v[1]!r}")
        print(f"idsw_mean {v[2]!r}")
        print(f"pin_ok {v[3]}")
    elif a.mode == "proxy-d18":
        print(f"hota_ci_lower {v[0]!r}")
        print(f"idsw_mean {v[1]!r}")
        print(f"time_cand {v[2]!r}")
        print(f"time_base {v[3]!r}")
        print(f"time_diff {v[4]!r}")
        print(f"pin_ok {v[5]}")
    elif a.mode == "proxy-s8":
        print(f"proxy_s8_diff {v[0]!r}")
    elif a.mode == "proxy-d8":
        print(f"proxy_d8_mean_diff {v[0]!r}")
        print(f"proxy_d8_ci_lower {v[1]!r}")
    elif a.mode == "proxy":
        print(f"proxy_every_margin {v[0]!r}")
        print(f"proxy_rel_gain {v[1]!r}")
    else:
        print(repr(v[0]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
