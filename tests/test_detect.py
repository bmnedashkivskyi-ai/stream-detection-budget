import numpy as np
import pytest

from sdb import detect


def test_model_choices_and_default():
    assert set(detect.MODELS) == {"resnet50_fpn_v2", "mobilenet_v3_large_fpn",
                                  "mobilenet_v3_large_320_fpn"}
    assert detect.DEFAULT_MODEL == "resnet50_fpn_v2"


def test_build_model_no_weights_keeps_min_score():
    for name in detect.MODELS:
        m, w = detect.build_model(name, pretrained=False)
        assert w is None
        assert m.roi_heads.score_thresh == detect.MIN_SCORE


def test_build_model_unknown_name():
    with pytest.raises(ValueError):
        detect.build_model("nope", pretrained=False)


def test_saved_keys(tmp_path):
    keys = detect.saved_arrays([np.zeros((0, 4))], [np.zeros(0)], [np.zeros(0, np.int32)],
                               [1.0], 1, detect.DEFAULT_MODEL)
    assert "model" not in keys
    keys = detect.saved_arrays([np.zeros((0, 4))], [np.zeros(0)], [np.zeros(0, np.int32)],
                               [1.0], 1, "mobilenet_v3_large_fpn")
    assert str(keys["model"]) == "mobilenet_v3_large_fpn"


def test_deterministic_flag_parsed_and_default_off(monkeypatch):
    import torch
    calls = []
    monkeypatch.setattr(detect, "enable_deterministic", lambda: calls.append(1))
    monkeypatch.setattr(detect, "load_model", lambda *a, **k: (None, None))
    monkeypatch.setattr(detect, "detect_sequence", lambda *a, **k: None)
    base = ["--data", "d", "--seqs", "s", "--out", "o", "--device", "cpu"]
    assert detect.main(base) == 0 and calls == []
    assert detect.main(base + ["--deterministic"]) == 0 and calls == [1]
