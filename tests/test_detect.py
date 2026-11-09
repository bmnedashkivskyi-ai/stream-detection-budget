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
