"""sdb.e2e_time (D21, OC-158..OC-162): CPU only, stub detectors, synthetic JPEG sequences."""
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from sdb import detect, e2e_time
from sdb.track import run_sequence, stride_schedule, write_mot

ROOT = Path(__file__).resolve().parents[1]
W, H, N = 96, 64, 25
PERSON = np.array([[10.0, 10.0, 30.0, 50.0], [50.0, 12.0, 72.0, 54.0]], np.float32)
P_SCORE = np.array([0.9, 0.8], np.float32)
LIGHT = PERSON + np.float32(1.5)
L_SCORE = np.array([0.7, 0.6], np.float32)
OTHER = np.array([[0.0, 0.0, 5.0, 5.0]], np.float32)   # a non-person box the filter must drop


class Stub:
    """A detector stub: fixed person boxes plus one non-person box, whatever the image."""

    def __init__(self, boxes, scores):
        self.boxes, self.scores, self.calls = boxes, scores, 0

    def __call__(self, imgs):
        assert len(imgs) == 1 and imgs[0].ndim == 3
        self.calls += 1
        b = np.concatenate([OTHER, self.boxes])
        s = np.concatenate([np.array([0.99], np.float32), self.scores])
        lab = np.array([3] + [detect.COCO_PERSON] * len(self.boxes), np.int64)
        return [{"boxes": torch.from_numpy(b), "scores": torch.from_numpy(s),
                 "labels": torch.from_numpy(lab)}]


def _cache(boxes, scores, n, model=None):
    d = dict(boxes=np.tile(boxes, (n, 1)), scores=np.tile(scores, n),
             frame=np.repeat(np.arange(1, n + 1, dtype=np.int32), len(boxes)),
             n_frames=np.int32(n), ms_per_frame=np.arange(n, dtype=np.float32))
    if model is not None:
        d["model"] = np.array(model)
    return d


def _build(root, names=("seqA", "seqB"), n=N):
    import cv2
    for i, name in enumerate(names):
        d = root / "data" / name / "img1"
        d.mkdir(parents=True)
        rng = np.random.default_rng(i)
        for t in range(1, n + 1):
            img = rng.integers(0, 40, (H, W, 3), dtype=np.uint8)
            for b in PERSON:
                x1, y1, x2, y2 = (b + 0.3 * t).astype(int)
                img[y1:y2, x1:x2] = (180, 120, 60)
            cv2.imwrite(str(d / f"{t:08d}.jpg"), img)
        (root / "dets").mkdir(exist_ok=True)
        (root / "light").mkdir(exist_ok=True)
        np.savez(root / "dets" / f"{name}.npz", **_cache(PERSON, P_SCORE, n))
        np.savez(root / "light" / f"{name}.npz",
                 **_cache(LIGHT, L_SCORE, n, "mobilenet_v3_large_fpn"))
    shutil.copy(ROOT / "configs/d10_attempt01.json", root / "cfg.json")
    return root


def _files(root, name="seqA"):
    return sorted((root / "data" / name / "img1").glob("*.jpg"))


def _models():
    return {"heavy": (Stub(PERSON, P_SCORE), lambda x: x), "light": (Stub(LIGHT, L_SCORE), lambda x: x)}


def _cfg(root):
    from sdb.track import parse_light_config
    return parse_light_config(root / "cfg.json")[0]


def _load(root, name="seqA"):
    return (dict(np.load(root / "dets" / f"{name}.npz")),
            dict(np.load(root / "light" / f"{name}.npz")))


@pytest.fixture
def stubs(monkeypatch):
    """detect.load_model returns stubs; enable_deterministic is recorded (it must not be called)."""
    made = {"resnet50_fpn_v2": Stub(PERSON, P_SCORE), "mobilenet_v3_large_fpn": Stub(LIGHT, L_SCORE)}
    det_calls = []
    monkeypatch.setattr(detect, "load_model",
                        lambda device, name=detect.DEFAULT_MODEL: (made[name], lambda x: x))
    monkeypatch.setattr(detect, "enable_deterministic", lambda: det_calls.append(1))
    made["deterministic"] = det_calls
    return made


def _argv(root, *extra, seqs=("seqA", "seqB")):
    return ["--data", str(root / "data"), "--seqs", *seqs, "--dets", str(root / "dets"),
            "--light-dets", str(root / "light"), "--carrier-config", str(root / "cfg.json"),
            "--out", str(root / "out.csv"), "--device", "cpu", *extra]


def _rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _fake_clock(monkeypatch):
    ticks = iter(range(10 ** 7))
    monkeypatch.setattr(e2e_time, "_now", lambda: float(next(ticks)))


# ---- units ----

def test_arms_literal():
    assert e2e_time.ARMS == {"d10_s12": ("light", 12), "lk_s8": ("lk", 8), "lk_s4": ("lk", 4),
                             "lk_s12": ("lk", 12), "lk_s1": ("lk", 1)}


def test_detector_plan_counts():
    p = e2e_time.detector_plan(25, "light", 12)
    assert [t for t, _ in p] == list(range(1, 26))
    assert [t for t, k in p if k == "heavy"] == [1, 13, 25]
    # non-call frames t >= 2: 24 - 2 = 22 (the brief's "21" is an arithmetic slip; run_sequence agrees)
    assert sum(k == "light" for _, k in p) == 22
    p = e2e_time.detector_plan(25, "lk", 8)
    assert p == [(1, "heavy"), (9, "heavy"), (17, "heavy"), (25, "heavy")]
    assert e2e_time.detector_plan(5, "lk", 1) == [(t, "heavy") for t in range(1, 6)]


def test_truncate_cache():
    d = _cache(PERSON, P_SCORE, 10, "m")
    t = e2e_time.truncate_cache(d, 4)
    assert int(t["n_frames"]) == 4 and t["frame"].tolist() == [1, 1, 2, 2, 3, 3, 4, 4]
    assert np.array_equal(t["boxes"], d["boxes"][:8]) and np.array_equal(t["scores"], d["scores"][:8])
    assert t["ms_per_frame"].tolist() == [0.0, 1.0, 2.0, 3.0] and str(t["model"]) == "m"
    assert int(d["n_frames"]) == 10 and len(d["frame"]) == 20   # input untouched


def test_check_live_pass_and_failures():
    cache = _cache(PERSON, P_SCORE, 3)
    live = {t: (PERSON.copy(), P_SCORE.copy()) for t in (1, 2, 3)}
    e2e_time.check_live(live, cache, [1, 2, 3])
    near = {t: (PERSON + 0.005, P_SCORE + 5e-5) for t in (1, 3)}
    e2e_time.check_live(near, cache, [1, 3])
    with pytest.raises(e2e_time.CheckError, match="count"):
        e2e_time.check_live({1: (PERSON[:1], P_SCORE[:1])}, cache, [1])
    with pytest.raises(e2e_time.CheckError, match="box"):
        e2e_time.check_live({2: (PERSON + np.float32(0.02), P_SCORE)}, cache, [2])
    with pytest.raises(e2e_time.CheckError, match="score"):
        e2e_time.check_live({2: (PERSON, P_SCORE + np.float32(2e-4))}, cache, [2])
    with pytest.raises(e2e_time.CheckError):   # a frame the stage did not run
        e2e_time.check_live({}, cache, [1])


def test_detector_stage_filters_persons_and_times(tmp_path, monkeypatch):
    _build(tmp_path, names=("seqA",))
    _fake_clock(monkeypatch)
    m = _models()
    live, dec, det = e2e_time.detector_stage(_files(tmp_path), [(1, "heavy"), (2, "light"), (5, "heavy")],
                                             m, "cpu")
    assert sorted(live) == [1, 2, 5]
    assert np.array_equal(live[1][0], PERSON) and np.array_equal(live[2][0], LIGHT)
    assert np.array_equal(live[5][1], P_SCORE)
    assert m["heavy"][0].calls == 2 and m["light"][0].calls == 1
    assert dec == 3000.0 and det == 3000.0   # 1 tick per read+decode and per forward


@pytest.mark.parametrize("arm,calls,light,n_det", [("lk_s8", 4, 0, 4), ("d10_s12", 3, 22, 25),
                                                   ("lk_s1", 25, 0, 25)])
def test_time_arm_row_and_arithmetic(tmp_path, monkeypatch, arm, calls, light, n_det):
    _build(tmp_path, names=("seqA",))
    dets, ld = _load(tmp_path)
    _fake_clock(monkeypatch)
    row = e2e_time.time_arm(_files(tmp_path), arm, dets, ld, _cfg(tmp_path), _models(), "cpu",
                            None, True)
    assert row == {"arm": arm, "frames": N, "calls": calls, "light_frames": light,
                   "decode_ms": 1000.0 * n_det, "det_ms": 1000.0 * n_det, "track_ms": 1000.0,
                   "e2e_ms_per_frame": (2000.0 * n_det + 1000.0) / N}


def _ref(root, arm, name="seqA"):
    carrier, k = e2e_time.ARMS[arm]
    dets, ld = _load(root, name)
    kw = dict(carrier="light", light_dets=ld, carrier_cfg=_cfg(root)) if carrier == "light" else {}
    rows, _ = run_sequence(_files(root, name), dets, stride_schedule(k, 0), **kw)
    return rows


def test_time_arm_reference_check(tmp_path):
    _build(tmp_path, names=("seqA",))
    dets, ld = _load(tmp_path)
    ref = tmp_path / "ref.txt"
    write_mot(_ref(tmp_path, "d10_s12"), ref)
    e2e_time.time_arm(_files(tmp_path), "d10_s12", dets, ld, _cfg(tmp_path), _models(), "cpu", ref, False)
    b = bytearray(ref.read_bytes())
    b[-3] = ord("0") if b[-3] != ord("0") else ord("1")   # one byte
    ref.write_bytes(bytes(b))
    with pytest.raises(e2e_time.CheckError, match="reference"):
        e2e_time.time_arm(_files(tmp_path), "d10_s12", dets, ld, _cfg(tmp_path), _models(), "cpu",
                          ref, False)


def test_time_arm_box_check_against_cache(tmp_path):
    _build(tmp_path, names=("seqA",))
    dets, ld = _load(tmp_path)
    ld["scores"] = ld["scores"] + np.float32(2e-4)   # light cache off by more than SCORE_TOL
    m = _models()
    e2e_time.time_arm(_files(tmp_path), "lk_s8", dets, ld, _cfg(tmp_path), m, "cpu", None, True)
    with pytest.raises(e2e_time.CheckError):
        e2e_time.time_arm(_files(tmp_path), "d10_s12", dets, ld, _cfg(tmp_path), m, "cpu", None, True)
    e2e_time.time_arm(_files(tmp_path), "d10_s12", dets, ld, _cfg(tmp_path), m, "cpu", None, False)


def test_time_arm_call_count_check(tmp_path, monkeypatch):
    _build(tmp_path, names=("seqA",))
    dets, ld = _load(tmp_path)
    real = e2e_time.run_sequence

    def off_by_one(*a, **k):
        rows, n = real(*a, **k)
        return rows, n + 1
    monkeypatch.setattr(e2e_time, "run_sequence", off_by_one)
    with pytest.raises(e2e_time.CheckError, match="calls"):
        e2e_time.time_arm(_files(tmp_path), "lk_s4", dets, ld, _cfg(tmp_path), _models(), "cpu", None, False)


def test_time_arm_light_frame_check(tmp_path, monkeypatch):
    _build(tmp_path, names=("seqA",))
    dets, ld = _load(tmp_path)
    real = e2e_time.run_sequence

    def fewer_light(*a, **k):
        out = real(*a, **k)
        k["timing"]["light_frames"] -= 1
        return out
    monkeypatch.setattr(e2e_time, "run_sequence", fewer_light)
    with pytest.raises(e2e_time.CheckError, match="light"):
        e2e_time.time_arm(_files(tmp_path), "d10_s12", dets, ld, _cfg(tmp_path), _models(), "cpu", None, False)


# ---- main ----

def test_main_order_of_arms_and_checks(tmp_path, stubs, monkeypatch):
    _build(tmp_path)
    seen = []
    real = e2e_time.time_arm

    def rec(frame_files, arm, *a, **k):
        seen.append((Path(frame_files[0]).parts[-3], arm, a[-1], a[-2] is not None))
        return real(frame_files, arm, *a, **k)
    monkeypatch.setattr(e2e_time, "time_arm", rec)
    assert e2e_time.main(_argv(tmp_path)) == 0
    one = [("d10_s12", True, True), ("lk_s8", True, True), ("lk_s8", False, True), ("d10_s12", False, True),
           ("d10_s12", False, True), ("lk_s8", False, True),
           ("lk_s4", False, False), ("lk_s12", False, False), ("lk_s1", False, False)]
    assert seen == [("seqA", *x) for x in one] + [("seqB", *x) for x in one]
    rows = _rows(tmp_path / "out.csv")
    assert (tmp_path / "out.csv").read_text().splitlines()[0] == \
        "seq,arm,repeat,frames,calls,light_frames,decode_ms,det_ms,track_ms,e2e_ms_per_frame"
    assert [(r["seq"], r["arm"], r["repeat"]) for r in rows] == \
        [(q, a, r) for q in ("seqA", "seqB") for a, r in
         [("d10_s12", "1"), ("lk_s8", "1"), ("lk_s8", "2"), ("d10_s12", "2"), ("d10_s12", "3"),
          ("lk_s8", "3"), ("lk_s4", "1"), ("lk_s12", "1"), ("lk_s1", "1")]]
    for r in rows:
        assert float(r["e2e_ms_per_frame"]) == pytest.approx(
            (float(r["decode_ms"]) + float(r["det_ms"]) + float(r["track_ms"])) / int(r["frames"]))
    assert stubs["deterministic"] == []   # torch default settings, as the cache runs
    # warm-up: 20 frames of each detector once, then the scheduled frames of both sequences
    assert stubs["resnet50_fpn_v2"].calls == 20 + 2 * (3 * 3 + 3 * 4 + 7 + 3 + 25)
    assert stubs["mobilenet_v3_large_fpn"].calls == 20 + 2 * 3 * 22
    meta = json.loads((tmp_path / "out.csv.meta.json").read_text())
    assert meta["deterministic"] is False and meta["resumed"] is False and meta["end_time"] and meta["start_time"]
    assert set(meta["dets_sha256"]) == {"seqA", "seqB"} and set(meta["light_dets_sha256"]) == {"seqA", "seqB"}
    assert meta["carrier_config_sha256"] and "git_commit" in meta and "git_dirty" in meta
    assert {"torch", "torchvision", "opencv"} <= set(meta["versions"]) and "gpu_name" in meta


def test_main_ref_mismatch_stops_without_row(tmp_path, stubs):
    """Review Focus 1: one byte off in a gated reference stops the run; earlier sequences stay."""
    _build(tmp_path)
    for arm, d in (("d10_s12", "ref_d10"), ("lk_s8", "ref_lk8")):
        for q in ("seqA", "seqB"):
            write_mot(_ref(tmp_path, arm, q), tmp_path / d / f"{q}.txt")
    refs = ["--ref-d10", str(tmp_path / "ref_d10"), "--ref-lk8", str(tmp_path / "ref_lk8")]
    assert e2e_time.main(_argv(tmp_path, *refs)) == 0
    assert len(_rows(tmp_path / "out.csv")) == 18
    p = tmp_path / "ref_lk8" / "seqB.txt"
    b = bytearray(p.read_bytes())
    b[0] = ord("9") if b[0] != ord("9") else ord("8")
    p.write_bytes(bytes(b))
    assert e2e_time.main(_argv(tmp_path, *refs)) != 0
    rows = _rows(tmp_path / "out.csv")
    assert len(rows) == 9 and {r["seq"] for r in rows} == {"seqA"}


def test_main_missing_ref_file_refused(tmp_path, stubs):
    _build(tmp_path)
    for arm, d in (("d10_s12", "ref_d10"), ("lk_s8", "ref_lk8")):
        write_mot(_ref(tmp_path, arm, "seqA"), tmp_path / d / "seqA.txt")
    refs = ["--ref-d10", str(tmp_path / "ref_d10"), "--ref-lk8", str(tmp_path / "ref_lk8")]
    assert e2e_time.main(_argv(tmp_path, *refs)) != 0


def test_main_resume_after_crash(tmp_path, stubs, monkeypatch):
    """Review Focus 2: crash mid-sequence; resume keeps complete sequences, redoes the partial one."""
    _build(tmp_path)
    real = e2e_time.time_arm
    n = {"B": 0}

    def crash(frame_files, arm, *a, **k):
        if "seqB" in str(frame_files[0]):
            n["B"] += 1
            if n["B"] == 5:
                raise RuntimeError("host crash")
        return real(frame_files, arm, *a, **k)
    monkeypatch.setattr(e2e_time, "time_arm", crash)
    with pytest.raises(RuntimeError, match="host crash"):
        e2e_time.main(_argv(tmp_path))
    out = tmp_path / "out.csv"
    before = out.read_bytes()
    assert {r["seq"] for r in _rows(out)} == {"seqA"} and len(_rows(out)) == 9
    # a partial sequence on disk too (hand-made): it is dropped and redone
    with open(out, "a") as fh:
        fh.write("seqB,d10_s12,1,25,3,22,1.0,1.0,1.0,0.12\n")
    seen = []

    def rec(frame_files, arm, *a, **k):
        seen.append(Path(frame_files[0]).parts[-3])
        return real(frame_files, arm, *a, **k)
    monkeypatch.setattr(e2e_time, "time_arm", rec)
    assert e2e_time.main(_argv(tmp_path, "--resume")) == 0
    assert seen == ["seqB"] * 9
    assert out.read_bytes().startswith(before)
    rows = _rows(out)
    assert len(rows) == 18 and [r["repeat"] for r in rows[9:12]] == ["1", "1", "2"]
    assert json.loads((tmp_path / "out.csv.meta.json").read_text())["resumed"] is True


def test_main_resume_refuses_foreign_file(tmp_path, stubs):
    _build(tmp_path)
    (tmp_path / "out.csv").write_text("a,b\n1,2\n")
    assert e2e_time.main(_argv(tmp_path, "--resume")) != 0


def test_main_without_resume_starts_fresh(tmp_path, stubs):
    _build(tmp_path)
    (tmp_path / "out.csv").write_text("seq,arm\nstale,row\n")
    assert e2e_time.main(_argv(tmp_path, seqs=("seqA",))) == 0
    assert {r["seq"] for r in _rows(tmp_path / "out.csv")} == {"seqA"}


def test_main_limit_truncates_caches(tmp_path, stubs):
    """Review Focus 3: --limit N truncates both caches so run_sequence's frame checks pass."""
    _build(tmp_path)
    assert e2e_time.main(_argv(tmp_path, "--limit", "15")) == 0
    rows = _rows(tmp_path / "out.csv")
    assert len(rows) == 18 and {r["frames"] for r in rows} == {"15"}
    lk8 = [r for r in rows if r["arm"] == "lk_s8"]
    d10 = [r for r in rows if r["arm"] == "d10_s12"]
    assert {r["calls"] for r in lk8} == {"2"} and {r["light_frames"] for r in lk8} == {"0"}
    assert {(r["calls"], r["light_frames"]) for r in d10} == {("2", "13")}


def test_main_limit_refused_with_refs(tmp_path, stubs):
    _build(tmp_path)
    (tmp_path / "r").mkdir()
    for flag in ("--ref-d10", "--ref-lk8"):
        with pytest.raises(SystemExit) as e:
            e2e_time.main(_argv(tmp_path, "--limit", "10", flag, str(tmp_path / "r")))
        assert e.value.code == 2


def test_main_refs_go_together(tmp_path, stubs):
    _build(tmp_path)
    (tmp_path / "r").mkdir()
    with pytest.raises(SystemExit):
        e2e_time.main(_argv(tmp_path, "--ref-d10", str(tmp_path / "r")))


def test_main_light_model_mismatch_refused(tmp_path, stubs):
    _build(tmp_path)
    d = dict(np.load(tmp_path / "light" / "seqA.npz"))
    d["model"] = np.array("mobilenet_v3_large_320_fpn")
    np.savez(tmp_path / "light" / "seqA.npz", **d)
    assert e2e_time.main(_argv(tmp_path)) != 0
    assert not (tmp_path / "out.csv").exists()


# ---- --resume consistency (controller ruling after Task 1 review) ----

def _crashed_run(tmp_path, monkeypatch, *extra):
    """A run that crashes in seqB after seqA completed (meta and CSV left behind)."""
    real = e2e_time.time_arm
    n = {"B": 0}

    def crash(frame_files, arm, *a, **k):
        if "seqB" in str(frame_files[0]):
            n["B"] += 1
            if n["B"] == 5:
                raise RuntimeError("host crash")
        return real(frame_files, arm, *a, **k)
    with monkeypatch.context() as m:
        m.setattr(e2e_time, "time_arm", crash)
        with pytest.raises(RuntimeError, match="host crash"):
            e2e_time.main(_argv(tmp_path, *extra))


def _frozen(tmp_path):
    return ((tmp_path / "out.csv").read_bytes(), (tmp_path / "out.csv.meta.json").read_bytes())


def test_resume_refused_when_cache_changed(tmp_path, stubs, monkeypatch):
    _build(tmp_path)
    _crashed_run(tmp_path, monkeypatch)
    before = _frozen(tmp_path)
    d = dict(np.load(tmp_path / "dets" / "seqA.npz"))
    d["scores"] = d["scores"] * np.float32(0.5)
    np.savez(tmp_path / "dets" / "seqA.npz", **d)
    assert e2e_time.main(_argv(tmp_path, "--resume")) == 2
    assert _frozen(tmp_path) == before
    d = dict(np.load(tmp_path / "light" / "seqB.npz"))
    d["scores"] = d["scores"] * np.float32(0.5)
    np.savez(tmp_path / "light" / "seqB.npz", **d)
    assert e2e_time.main(_argv(tmp_path, "--resume")) == 2
    assert _frozen(tmp_path) == before


def test_resume_refused_when_config_changed(tmp_path, stubs, monkeypatch):
    _build(tmp_path)
    _crashed_run(tmp_path, monkeypatch)
    before = _frozen(tmp_path)
    cfg = json.loads((tmp_path / "cfg.json").read_text())
    (tmp_path / "cfg.json").write_text(json.dumps(cfg, indent=4) + "\n")
    assert e2e_time.main(_argv(tmp_path, "--resume")) == 2
    assert _frozen(tmp_path) == before


def test_resume_refused_when_limit_changed(tmp_path, stubs, monkeypatch):
    _build(tmp_path)
    _crashed_run(tmp_path, monkeypatch, "--limit", "15")
    before = _frozen(tmp_path)
    assert e2e_time.main(_argv(tmp_path, "--resume", "--limit", "16")) == 2
    assert e2e_time.main(_argv(tmp_path, "--resume")) == 2
    assert _frozen(tmp_path) == before
    assert e2e_time.main(_argv(tmp_path, "--resume", "--limit", "15")) == 0


def test_resume_refused_when_sequence_list_changed(tmp_path, stubs, monkeypatch):
    _build(tmp_path, names=("seqA", "seqB", "seqC"))
    _crashed_run(tmp_path, monkeypatch)
    before = _frozen(tmp_path)
    assert e2e_time.main(_argv(tmp_path, "--resume", seqs=("seqA", "seqB", "seqC"))) == 2
    assert _frozen(tmp_path) == before


def test_resume_refused_when_kept_row_frames_differ(tmp_path, stubs, monkeypatch):
    _build(tmp_path)
    _crashed_run(tmp_path, monkeypatch)
    out = tmp_path / "out.csv"
    rows = _rows(out)
    for r in rows:
        r["frames"] = "24"
    e2e_time.write_csv(out, rows)
    before = _frozen(tmp_path)
    assert e2e_time.main(_argv(tmp_path, "--resume")) == 2
    assert _frozen(tmp_path) == before


def test_resume_refused_without_previous_meta(tmp_path, stubs, monkeypatch):
    _build(tmp_path)
    _crashed_run(tmp_path, monkeypatch)
    (tmp_path / "out.csv.meta.json").unlink()
    assert e2e_time.main(_argv(tmp_path, "--resume")) == 2
    assert not (tmp_path / "out.csv.meta.json").exists()
