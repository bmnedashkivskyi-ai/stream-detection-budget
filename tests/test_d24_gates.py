"""D24 gate modes G-0053..G-0055 (sdb/gate_stats.py): the D23 logic with the 40 PersonPath22 uids of
research/gates/G-0053.toml (= data_manifest/d24_pp22_videos.txt), seed 20261209, the pp22 RT-DETR and light
manifests and the committed keyframes.json sha256 in every meta. Inputs are fixtures in tmp_path."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import sdb.gate_stats as gs
from sdb.gate_stats import compute, main

FIELDS = ["schedule", "phase", "seq", "calls", "frames", "HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW",
          "config_sha256"]
UIDS = [  # the 40 of research/gates/G-0053.toml, in its (sample) order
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
]
KFSHA = "ab" * 32
GATES = (("G-0053", -1e9), ("G-0054", 1e9), ("G-0055", -1e9))
RT = {q: f"{i + 1:064x}" for i, q in enumerate(UIDS)}
LIGHT = {q: f"{i + 500:064x}" for i, q in enumerate(UIDS)}
CARRIER = b'{"carrier": "d10 fixture"}\n'


def _vals(seed, k, seqs):
    rng = np.random.default_rng(seed)
    return {q: {"HOTA": list(rng.normal(50, 5, k)), "IDSW": list(rng.integers(0, 30, k).astype(float))}
            for q in reversed(seqs)}


def _rows(vals, schedule, k):
    return [dict(schedule=schedule, phase=p if k > 1 else -1, seq=q, calls=1, frames=100, HOTA=c["HOTA"][p],
                 DetA=0, AssA=0, MOTA=0, IDF1=0, IDSW=c["IDSW"][p], config_sha256="")
            for q, c in vals.items() for p in range(k)]


def _write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return path


class Fx:
    """Every input of one D24 gate evaluation in a temp dir."""

    def __init__(self, d: Path, seqs=UIDS):
        self.d = d
        d.mkdir(parents=True, exist_ok=True)
        self.man = d / "d24_pp22_rtdetr.sha256"
        self.man.write_text("".join(f"{RT[q]}  runs/dets_rtdetr/pp22/{q}.npz\n" for q in sorted(UIDS)))
        self.light = d / "d24_pp22_light.sha256"
        self.light.write_text("".join(f"{LIGHT[q]}  runs/dets_light/pp22/{q}.npz\n" for q in sorted(UIDS)))
        self.carrier = d / "d10_attempt01.json"
        self.carrier.write_bytes(CARRIER)
        self.d10 = _vals(71, 12, seqs)
        self.lk = {k: _vals(72 + k, k, seqs) for k in (4, 8, 12, 16)}
        rows = _rows(_vals(90, 1, seqs), "every", 1)
        for k in (4, 8, 12, 16):
            rows += _rows(self.lk[k], f"stride{k}", k)
        self.cand = _write(d / "d10.csv", _rows(self.d10, "stride12", 12))
        self.base = _write(d / "lk.csv", rows)
        self.meta(self.cand, tracker="light")
        self.meta(self.base)

    def meta(self, path, tracker="lk", **over):
        m = {"tracker": tracker, "det_score": 0.6, "dets_sha256": dict(RT), "argv": [], "config_sha256": None,
             "git_commit": "c0ffee", "eval_frames_sha256": KFSHA}
        if tracker == "light":
            m["carrier_config_sha256"] = hashlib.sha256(CARRIER).hexdigest()
            m["light_dets_sha256"] = dict(LIGHT)
        for k, v in over.items():
            if v is _DROP:
                del m[k]
            else:
                m[k] = v
        Path(str(path) + ".meta.json").write_text(json.dumps(m))

    def paths(self, mode):
        return [self.cand, self.base] if mode != "G-0055" else [self.base]

    def run(self, mode, t=0.6, paths=None, kf=KFSHA):
        return compute(mode, self.paths(mode) if paths is None else paths, det_score=t, manifest=self.man,
                       carrier=self.carrier, light_manifest=self.light, eval_frames_sha=kf)


_DROP = object()


def _direct(d):
    n = len(d)
    idx = np.random.default_rng(20261209).integers(0, n, size=(10000, n))
    return float(np.percentile(d[idx].mean(axis=1), 2.5))


def test_d24_constants_and_d23_untouched():
    assert gs.SEED_D24 == 20261209
    assert gs.D24_GATES == {"G-0053": gs.BAD, "G-0054": gs.BAD_HI, "G-0055": gs.BAD}
    root = Path(gs.__file__).resolve().parents[1]
    assert gs.D24_MANIFEST == root / "data_manifest/d24_pp22_rtdetr.sha256"
    assert gs.D24_LIGHT_MANIFEST == root / "data_manifest/d24_pp22_light.sha256"
    assert gs.D24_KEYFRAMES_SHA256 == "bb3a1a9a070582c90d03b86039783a4b745edf0dec02866aedaa6c76ba535d68"
    assert gs.D24_SEQS == sorted(UIDS) and len(set(UIDS)) == 40
    # the committed sample manifest is the gate's sequence list
    assert gs.D24_SEQS == sorted(l.strip() for l in (root / "data_manifest/d24_pp22_videos.txt").read_text()
                                 .splitlines() if l.strip())
    for g in ("G-0053", "G-0054", "G-0055"):   # and the list and sha written in the committed gate text
        txt = (root / f"research/gates/{g}.toml").read_text()
        assert "eval_frames_sha256 " + gs.D24_KEYFRAMES_SHA256 in txt and ", ".join(UIDS) in txt
    assert gs.D24_CARRIER == root / "configs/d10_attempt01.json"
    assert gs.SEED_D23 == 20261208 and gs.D23_GATES == {"G-0050": gs.BAD, "G-0051": gs.BAD_HI, "G-0052": gs.BAD}


def test_d24_values_equal_direct_bootstrap(tmp_path):
    f = Fx(tmp_path)
    q = sorted(UIDS)
    dh = np.array([np.mean(f.d10[s]["HOTA"]) - np.mean(f.lk[8][s]["HOTA"]) for s in q])
    di = np.array([np.mean(f.d10[s]["IDSW"]) - np.mean(f.lk[8][s]["IDSW"]) for s in q])
    d5 = np.array([np.mean(f.lk[8][s]["HOTA"]) - np.mean(f.lk[12][s]["HOTA"]) for s in q])
    assert f.run("G-0053") == [pytest.approx(_direct(dh), abs=1e-9)]
    assert f.run("G-0054") == [pytest.approx(float(np.mean(di)), abs=1e-9)]
    assert f.run("G-0055") == [pytest.approx(_direct(d5), abs=1e-9)]
    assert _direct(dh) != pytest.approx(  # the seed matters: D23's seed gives another value
        float(np.percentile(dh[np.random.default_rng(20261208).integers(0, 40, (10000, 40))].mean(1), 2.5)))


@pytest.mark.parametrize("how", ["cand_meta", "base_meta", "missing_key", "null", "default_constant"])
@pytest.mark.parametrize("mode,bad", GATES)
def test_d24_keyframes_sha_sentinel(tmp_path, mode, bad, how):
    f = Fx(tmp_path)
    assert f.run(mode) != [bad]
    if how == "cand_meta":
        if mode == "G-0055":
            return
        f.meta(f.cand, tracker="light", eval_frames_sha256="0" * 64)
    elif how == "base_meta":
        f.meta(f.base, eval_frames_sha256="0" * 64)
    elif how == "missing_key":
        f.meta(f.base, eval_frames_sha256=_DROP)
    elif how == "null":
        f.meta(f.base, eval_frames_sha256=None)
    elif how == "default_constant":   # the metas carry KFSHA, the gate's constant is the committed sha
        assert f.run(mode, kf=None) == [bad]
        return
    assert f.run(mode) == [bad]


@pytest.mark.parametrize("mode,bad", GATES)
def test_d24_wrong_uid_set_in_csv_is_sentinel(tmp_path, mode, bad):
    f = Fx(tmp_path / "a", seqs=UIDS[:-1])   # 39 sequences in the CSVs
    assert f.run(mode) == [bad]
    other = UIDS[:-1] + ["uid_vid_99999"]   # 40, one not in the manifest
    f = Fx(tmp_path / "b", seqs=other)
    assert f.run(mode) == [bad]


@pytest.mark.parametrize("which", ["rt", "light"])
@pytest.mark.parametrize("how", ["drop", "extra", "dup", "other_dir", "sha_differs", "no_file", "d23_path"])
@pytest.mark.parametrize("mode,bad", GATES)
def test_d24_wrong_manifests_are_sentinel(tmp_path, mode, bad, which, how):
    f = Fx(tmp_path)
    p, sha, d = (f.man, RT, "dets_rtdetr") if which == "rt" else (f.light, LIGHT, "dets_light")
    lines = [f"{sha[q]}  runs/{d}/pp22/{q}.npz" for q in sorted(UIDS)]
    if how == "drop":
        lines = lines[1:]
    elif how == "extra":
        lines.append(f"{'f' * 64}  runs/{d}/pp22/uid_vid_99999.npz")
    elif how == "dup":
        lines.append(lines[0])
    elif how == "other_dir":
        lines[3] = lines[3].replace("/pp22/", "/train2/")
    elif how == "sha_differs":
        lines[5] = "e" * 64 + lines[5][64:]
    elif how == "d23_path":
        lines = [x.replace("/pp22/", "/train2/") for x in lines]
    p.write_text("".join(x + "\n" for x in lines))
    if how == "no_file":
        p.unlink()
    got = f.run(mode)
    if which == "light" and mode == "G-0055":
        assert got != [bad]   # G-0055 reads the LK file only; the light manifest does not enter
    else:
        assert got == [bad]


@pytest.mark.parametrize("mode,bad", GATES)
def test_d24_meta_checks_as_d23(tmp_path, mode, bad):
    cases = [("base", dict(det_score=0.5)), ("base", dict(tracker="light")), ("base", dict(dets_sha256=_DROP)),
             ("cand", dict(det_score=0.5)), ("cand", dict(tracker="lk")), ("cand", dict(git_commit="other")),
             ("cand", dict(carrier_config_sha256="0" * 64)), ("cand", dict(light_dets_sha256=dict(RT))),
             ("base", dict(det_score=True))]
    for i, (which, over) in enumerate(cases):
        if which == "cand" and mode == "G-0055":
            continue
        f = Fx(tmp_path / str(i))
        rest = {k: v for k, v in over.items() if k != "tracker"}
        tracker = over.get("tracker", "light" if which == "cand" else "lk")
        f.meta(f.cand if which == "cand" else f.base, tracker=tracker, **rest)
        assert f.run(mode) == [bad], (which, over)
    f = Fx(tmp_path / "t")
    assert f.run(mode, t=0.5) == [bad] and f.run(mode, t=None) == [bad]
    assert f.run(mode, paths=[f.base, f.base, f.base]) == [bad]


def test_d24_cli(tmp_path, monkeypatch, capsys):
    f = Fx(tmp_path)
    for name, attr in (("man", "D24_MANIFEST"), ("light", "D24_LIGHT_MANIFEST"), ("carrier", "D24_CARRIER")):
        monkeypatch.setattr(gs, attr, getattr(f, name))
    monkeypatch.setattr(gs, "D24_KEYFRAMES_SHA256", KFSHA)
    for mode, _ in GATES:
        args = [mode, *map(str, f.paths(mode))]
        assert main(args + ["--det-score", "0.6"]) == 0
        assert float(capsys.readouterr().out) == pytest.approx(f.run(mode)[0])
        with pytest.raises(SystemExit) as e:
            main(args)
        assert e.value.code == 2
    with pytest.raises(SystemExit) as e:   # G-0053/54 take two CSVs, G-0055 one
        main(["G-0053", str(f.base), "--det-score", "0.6"])
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        main(["G-0055", str(f.cand), str(f.base), "--det-score", "0.6"])
    assert e.value.code == 2


# ---- fix round 1: det_score is the literal 0.6 of the gate text ----

@pytest.mark.parametrize("mode,bad", GATES)
def test_d24_det_score_is_literal_0_6(tmp_path, mode, bad):
    assert gs.D24_DET_SCORE == 0.6
    f = Fx(tmp_path)
    f.meta(f.base, det_score=0.5)
    if mode != "G-0055":
        f.meta(f.cand, tracker="light", det_score=0.5)
    assert f.run(mode, t=0.5) == [bad]   # files and flag agree on 0.5: still the sentinel
    f.meta(f.base, det_score=0.6000001)
    assert f.run(mode, t=0.6000001) == [bad]


def test_d24_cli_requires_det_score_0_6(tmp_path, monkeypatch, capsys):
    f = Fx(tmp_path)
    for name, attr in (("man", "D24_MANIFEST"), ("light", "D24_LIGHT_MANIFEST"), ("carrier", "D24_CARRIER")):
        monkeypatch.setattr(gs, attr, getattr(f, name))
    monkeypatch.setattr(gs, "D24_KEYFRAMES_SHA256", KFSHA)
    for mode, _ in GATES:
        with pytest.raises(SystemExit) as e:
            main([mode, *map(str, f.paths(mode)), "--det-score", "0.5"])
        assert e.value.code == 2 and "0.6" in capsys.readouterr().err
    assert main(["G-0050", str(f.cand), str(f.base), "--det-score", "0.5"]) == 0   # D23 modes unchanged
