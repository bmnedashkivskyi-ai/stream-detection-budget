"""Goal 07 direction 2: own person, event classifier and oracle hooks (research/diagnostics)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from sdb.track import iou_matrix, run_sequence, snap_boxes, stride_schedule

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "goal07_dir2_lib", ROOT / "research/diagnostics/goal07_dir2_lib.py")
lib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lib)


def _bx(*rows):
    return np.array(rows, np.float32).reshape(-1, 4)


def _row(t, tid, b):
    x1, y1, x2, y2 = b
    return (t, tid, x1, y1, x2 - x1, y2 - y1, 1.0)


def _gt(*items):
    ids = np.array([i for i, _ in items], np.int64)
    return ids, _bx(*[b for _, b in items])


def test_load_gt_xyxy(tmp_path):
    p = tmp_path / "gt.txt"
    p.write_text("1, 0, 83, 421, 88, 130, 1, 1, 1\n1, 4, 10, 20, 5, 6, 1, 1, 1\n"
                 "3, 0, 84, 420, 88, 130, 1, 1, 1\n")
    gt = lib.load_gt(p)
    assert sorted(gt) == [1, 3]
    ids, boxes = gt[1]
    assert list(ids) == [0, 4]
    assert np.allclose(boxes, [[83, 421, 171, 551], [10, 20, 15, 26]])


def test_call_frames_match_stride_schedule():
    assert lib.call_frames(30, 12, 0) == [1, 13, 25]
    assert lib.call_frames(30, 12, 4) == [1, 5, 17, 29]
    assert lib.call_frames(10, 12, 8) == [1, 9]


def test_own_person_from_last_call_only():
    A, B, C = [0, 0, 10, 20], [50, 0, 60, 20], [200, 0, 210, 20]
    gt = {1: _gt((7, A), (9, [100, 0, 110, 20])),
          2: _gt((9, B), (7, A)),                      # non-call frame: never consulted
          3: _gt((8, A), (9, B), (7, C)),
          4: _gt((8, A), (9, B), (7, C))}
    rows = [_row(1, 1, A), _row(1, 2, B),             # call 1: tid 1 -> 7; tid 2 no match
            _row(2, 1, [30, 0, 40, 20]), _row(2, 2, B),
            _row(3, 1, A), _row(3, 2, B), _row(3, 3, C),  # call 3: 1 -> 8, 2 -> 9, 3 born -> 7
            _row(4, 1, [300, 0, 310, 20]), _row(4, 2, B), _row(4, 3, C)]
    own = lib.own_person(rows, gt, [1, 3])
    assert own == {(1, 2): 7, (1, 4): 8, (2, 4): 9, (3, 4): 7}
    # tid 2 at frame 2 has no own person and enters no event although its box sits on id 9
    out = _bx([30, 0, 40, 20], B)
    ev = lib.classify(2, [1, 2], [True, True], out, _bx(), np.zeros(0, np.float32), out,
                      {"pairs": [], "vetoed": [], "snapped": [], "light_idx": []}, gt[2], own)
    assert ev == [(1, "H3none")]


def _frame():
    """One frame, one region per track (x offset 1000 k). Own person box g = [X, 0, X+10, 20]."""
    G = lambda X: [X, 0, X + 10, 20]  # noqa: E731
    sh = lambda b, X: [b[0] + X, b[1], b[2] + X, b[3]]  # noqa: E731
    tracks, light, gtl, own = [], [], [], {}
    t = 5

    def add(tid, pre, rep=True, gid=None, g_present=True, lights=()):
        X = 1000 * len(tracks)
        tracks.append((tid, sh(pre, X), rep))
        for b, s in lights:
            light.append((sh(b, X), s))
        if gid is not None:
            own[(tid, t)] = gid
            if g_present:
                gtl.append((gid, G(X)))

    add(1, [5, 0, 15, 20], gid=101, lights=[([6, 0, 16, 20], 0.9)])                 # H4
    add(2, [5, 0, 15, 20], gid=102, lights=[([2.5, 0, 12.5, 20], 0.9),
                                            ([8, 0, 18, 20], 0.9)])                  # H1
    add(3, [4, 0, 14, 20], gid=103, lights=[([0, 0, 10, 20], 0.9)])                  # H2a
    add(4, [7, 0, 17, 20], gid=104, lights=[([0, 0, 10, 20], 0.9)])                  # H2b
    add(5, [30, 0, 40, 20], gid=105, lights=[([0, 0, 10, 20], 0.9)])                 # H2c
    # H2taken: g's light box is snapped to track 13 (no own person, not an event)
    X = 1000 * len(tracks)
    add(6, [7, 0, 17, 20], gid=106, lights=[([0, 0, 10, 20], 0.9)])
    tracks.append((13, [X + 0.5, 0, X + 10.5, 20], True))
    # g's light box only paired with track 16 in a vetoed pair: not taken, so H2a
    X = 1000 * len(tracks)
    add(15, [4, 0, 14, 20], gid=115, lights=[([0, 0, 10, 20], 0.9)])
    tracks.append((16, [X + 0.5, 0, X + 10.5, 20], True))
    add(7, [30, 0, 40, 20], gid=107, lights=[([0, 0, 10, 20], 0.3)])                # H3low
    add(14, [30, 0, 40, 20], gid=114, lights=[([0.5, 0, 10.5, 20], 0.1)])           # H3vlow
    add(8, [30, 0, 40, 20], gid=108, lights=[([30, 0, 40, 20], 0.1)])               # H3none
    # non-events
    add(9, [0, 0, 10, 20], gid=109)                          # on its own person
    add(10, [30, 0, 40, 20], rep=False, gid=110)              # not reported
    add(11, [30, 0, 40, 20])                                  # no own person
    add(12, [30, 0, 40, 20], gid=112, g_present=False)        # own person absent at t
    tids = [tid for tid, _, _ in tracks]
    rep = [r for _, _, r in tracks]
    pre = _bx(*[b for _, b, _ in tracks])
    la = _bx(*[b for b, _ in light])
    ls = np.array([s for _, s in light], np.float32)
    keep = np.flatnonzero(ls >= 0.5)
    detail = {}
    out = snap_boxes(pre, la[keep], 0.5, "replace", amb_iou=0.3, detail=detail)
    detail["light_idx"] = keep
    return t, tids, rep, pre, la, ls, out, detail, _gt(*gtl), own


def test_classify_exclusive_and_total():
    t, tids, rep, pre, la, ls, out, detail, gt_t, own = _frame()
    got = lib.classify(t, tids, rep, pre, la, ls, out, detail, gt_t, own)
    assert dict(got) == {1: "H4", 2: "H1", 3: "H2a", 4: "H2b", 5: "H2c", 6: "H2taken", 15: "H2a",
                         7: "H3low", 14: "H3vlow", 8: "H3none"}
    assert set(c for _, c in got) == set(lib.CLASSES) and len(lib.CLASSES) == 9
    # total: exactly the events by definition, each once
    ids, gb = gt_t
    n_ev = 0
    for i, tid in enumerate(tids):
        g = own.get((tid, t))
        if rep[i] and g is not None and g in ids:
            n_ev += iou_matrix(out[i:i + 1], gb[list(ids).index(g)][None])[0, 0] < 0.5
    assert len(got) == n_ev == len({tid for tid, _ in got}) == 10
    # a frame without GT has no events
    assert lib.classify(t, tids, rep, pre, la, ls, out, detail, None, own) == []


def test_oracle_o5_only_reported_with_gt():
    t, tids, rep, pre, la, ls, out, detail, gt_t, own = _frame()
    gt = {t: gt_t}
    args = (t, tids, rep, pre.copy(), la, ls, out.copy(), detail)
    res = lib.make_oracle("O5", gt, own)(*args)
    assert np.array_equal(pre, args[3]) and np.array_equal(out, args[6])   # inputs untouched
    ids, gb = gt_t
    for i, tid in enumerate(tids):
        g = own.get((tid, t))
        if rep[i] and g is not None and g in ids:
            assert np.array_equal(res[i], gb[list(ids).index(g)])
        else:
            assert np.array_equal(res[i], out[i])
    assert {tids[i] for i in range(len(tids)) if not np.array_equal(res[i], out[i])} == \
        {1, 2, 3, 4, 5, 6, 7, 8, 14, 15}
    # no GT at the frame: nothing changes
    assert np.array_equal(lib.make_oracle("O5", {}, own)(*args), out)


def test_oracle_o1_snaps_only_own_person_vetoed():
    t, tids, rep, pre, la, ls, out, detail, gt_t, own = _frame()
    li = detail["light_idx"]
    vetoed = {tids[i]: la[li[j]] for i, j in detail["vetoed"]}
    assert set(vetoed) == {2, 16}          # 2: IoU(j, g) >= 0.5; 16 holds 15's own person's box
    res = lib.make_oracle("O1", {t: gt_t}, own)(t, tids, rep, pre, la, ls, out, detail)
    changed = {tids[i] for i in range(len(tids)) if not np.array_equal(res[i], out[i])}
    assert changed == {2}                  # 16 has no own person; 15 was not paired
    assert np.array_equal(res[tids.index(2)], vetoed[2])


def test_oracle_o2_o3_o4():
    t, tids, rep, pre, la, ls, out, detail, gt_t, own = _frame()
    gt = {t: gt_t}
    a = (t, tids, rep, pre, la, ls, out, detail)
    ch = lambda res: {tids[i] for i in range(len(tids))  # noqa: E731
                      if not np.array_equal(res[i], out[i])}
    # O2: unsnapped tracks to their own person's light box (score >= 0.5), whatever the
    # track IoU; 6's box is snapped to 13 (taken); 15's is only paired (vetoed) with 16, so 15
    # takes it; 14's box scores 0.1 (below O3's 0.2)
    o2 = lib.make_oracle("O2", gt, own)(*a)
    assert ch(o2) == {2, 3, 4, 5, 15}
    o3 = lib.make_oracle("O3", gt, own)(*a)
    assert ch(o3) == {2, 3, 4, 5, 7, 15}
    assert np.array_equal(o3[tids.index(7)], la[ls == np.float32(0.3)][0])
    # O4: + the H4 snap of track 1 reverted to its pre-snap box
    o4 = lib.make_oracle("O4", gt, own)(*a)
    assert ch(o4) == {1, 2, 3, 4, 5, 7, 15}
    assert np.array_equal(o4[tids.index(1)], pre[tids.index(1)])
    with pytest.raises(ValueError):
        lib.make_oracle("O6", gt, own)


def test_oracle_o2_respects_taken_light_box():
    # two unsnapped tracks whose own persons share one light box: only the first gets it
    t = 2
    pre = _bx([30, 0, 40, 20], [60, 0, 70, 20])
    la = _bx([0, 0, 10, 20])
    gt = {t: _gt((1, [0, 0, 10, 20]), (2, [1, 0, 11, 20]))}
    own = {(5, t): 1, (6, t): 2}
    detail = {"pairs": [], "vetoed": [], "snapped": [], "light_idx": np.array([0])}
    res = lib.make_oracle("O2", gt, own)(t, [5, 6], [True, True], pre, la,
                                         np.array([0.9], np.float32), pre.copy(), detail)
    assert np.array_equal(res[0], la[0]) and np.array_equal(res[1], pre[1])


def test_online_own_matches_own_person(make_dataset, tmp_path):
    names = make_dataset(tmp_path, n_seq=1, n_frames=30)
    files = sorted((tmp_path / names[0] / "img1").glob("*.jpg"))
    dets = dict(np.load(tmp_path / f"{names[0]}.npz"))
    gt = lib.load_gt(tmp_path / names[0] / "gt" / "gt.txt")
    ld = dict(boxes=dets["boxes"] + 1.0, scores=dets["scores"], frame=dets["frame"],
              n_frames=np.int32(30))
    cfg = dict(carrier="light", light_model="m", light_score=0.5, snap_iou=0.5, snap="replace",
               amb_iou=0.3)
    calls = lib.call_frames(30, 12, 4)
    online = lib.OnlineOwn(gt, calls)
    seen = []

    def hook(t, tids, rep, pre, la, ls, out, detail):
        seen.extend(((tid, t), online.get((tid, t))) for tid, r in zip(tids, rep) if r)
        return out

    base, _ = run_sequence(files, dets, stride_schedule(12, 4), carrier="light", light_dets=ld,
                           carrier_cfg=cfg)
    rows, _ = run_sequence(files, dets, stride_schedule(12, 4), carrier="light", light_dets=ld,
                           carrier_cfg=cfg, snap_hook=hook, signal=online)
    assert rows == base                     # the recorder signal changes nothing
    own = lib.own_person(rows, gt, calls)
    assert len(own) > 0 and dict(seen) == {k: own.get(k) for k, _ in seen}
    assert {k for k, v in seen if v is not None} == set(own)
