import json
from math import floor

import pytest

from sdb.track import FrameState
from sdb.trigger import BudgetedTrigger, config_sha256, load_trigger, parse_trigger_config


def run(trig, n, confs):
    for t in range(2, n + 1):
        trig(FrameState(frame=t, frames_since_call=1, track_confs=list(confs)))
    return trig.calls


@pytest.mark.parametrize("n", [10, 17, 1203])
def test_cap_always_true(n):
    t = BudgetedTrigger(0.5, 0.25, 4, 16)
    assert 1 + run(t, n, [0.1, 0.1]) == 1 + floor((n - 1) / 16)


def test_never_trigger_uses_budget():
    # Rule never fires; the c_max=4 safety valve fires first at credit 4
    # (frame 65), then every 16 frames. Credit is not lost: up to c_max - 1 calls
    # stay in reserve at sequence end, so this is floor((1202 - 3*16)/16) = 72,
    # below the cap of 75 (see report).
    t = BudgetedTrigger(0.5, 0.25, 4, 16)
    assert run(t, 1203, [1.0, 1.0]) == 72
    assert run(BudgetedTrigger(0.5, 0.25, 4, 16), 1203, [1.0]) <= floor(1202 / 16)


def test_no_tracks_fires_when_credit():
    t = BudgetedTrigger(0.5, 0.25, 4, 16)
    fired = [f for f in range(2, 40)
             if t(FrameState(frame=f, frames_since_call=1, track_confs=[]))]
    assert fired[0] == 17


def test_threshold_strict():
    t = BudgetedTrigger(0.5, 0.25, 1e9, 16)
    assert run(t, 200, [0.5, 0.5]) == 0


def _phi(phi):
    t = BudgetedTrigger(0.5, phi, 1e9, 16)
    return run(t, 17, [0.1, 0.9, 0.9, 0.9])


def test_phi():
    assert _phi(0.25) == 1
    assert _phi(0.3) == 0


def test_load_trigger(tmp_path):
    p = tmp_path / "c.json"
    base = {"rule": "frac_low_conf", "tau": 0.4, "phi": 0.25, "c_max": 4, "budget": 16}
    p.write_text(json.dumps(base))
    t = load_trigger(p)
    assert t.tau == 0.4 and t.calls == 0
    assert len(config_sha256(p)) == 64
    for bad in ({**base, "tau": None}, {**base, "rule": "x"},
                {k: v for k, v in base.items() if k != "tau"}):
        p.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            load_trigger(p)


def test_load_trigger_budget_and_keys(tmp_path):
    p = tmp_path / "c.json"
    base = {"rule": "frac_low_conf", "tau": 0.4, "phi": 0.25, "c_max": 4, "budget": 16}
    for bad in ({**base, "budget": 8}, {k: v for k, v in base.items() if k != "budget"},
                {**base, "extra": 1}):
        p.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            load_trigger(p)


def test_parse_trigger_config_sha_of_parsed_bytes(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"rule": "frac_low_conf", "tau": 0.4, "phi": 0.25,
                             "c_max": 4, "budget": 16}))
    params, sha = parse_trigger_config(p)
    assert params == {"tau": 0.4, "phi": 0.25, "c_max": 4, "budget": 16, "min_gap": 0}
    assert sha == config_sha256(p)



def _st(frame, since, confs):
    return FrameState(frame=frame, frames_since_call=since, track_confs=list(confs))


def test_min_gap_blocks_rule_only():
    # gap = frames_since_call + 1. Rule fires only when gap >= min_gap.
    t = BudgetedTrigger(tau=0.5, phi=0.25, c_max=4, min_gap=8)
    t.credit = 1.0
    assert not t(_st(20, 6, [0.1]))   # gap 7 < 8: rule blocked (credit 1.0625 < c_max)
    assert t(_st(21, 7, [0.1]))       # gap 8: rule allowed
    assert t.calls == 1


def test_min_gap_does_not_block_full_credit():
    t = BudgetedTrigger(tau=0.5, phi=0.25, c_max=2, min_gap=8)
    t.credit = 1.95
    assert t(_st(30, 0, [1.0]))       # credit 2.0125 >= c_max fires even at gap 1


def test_min_gap_default_zero_keeps_old_behaviour():
    a = BudgetedTrigger(tau=0.5, phi=0.25, c_max=2)
    b = BudgetedTrigger(tau=0.5, phi=0.25, c_max=2, min_gap=0)
    seq = [(t, (t * 7) % 5, [0.1 if t % 3 else 0.9]) for t in range(2, 400)]
    assert [a(_st(*x)) for x in seq] == [b(_st(*x)) for x in seq]


def test_config_min_gap_optional(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"rule": "frac_low_conf", "tau": 0.5, "phi": 0.25,
                             "c_max": 2, "budget": 16, "min_gap": 8}))
    assert load_trigger(p).min_gap == 8
    p.write_text(json.dumps({"rule": "frac_low_conf", "tau": 0.5, "phi": 0.25,
                             "c_max": 2, "budget": 16}))
    assert load_trigger(p).min_gap == 0
