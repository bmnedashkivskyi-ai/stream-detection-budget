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


# --- D23: RT-DETR (transformers) path; tiny random-init model, nothing downloaded ---

def _tiny_rtdetr(id2label):
    from transformers import RTDetrConfig, RTDetrForObjectDetection, RTDetrImageProcessor
    from transformers import RTDetrResNetConfig
    torch_ = pytest.importorskip("torch")
    torch_.manual_seed(0)
    bb = RTDetrResNetConfig(embedding_size=16, hidden_sizes=[16, 32, 64, 128], depths=[1, 1, 1, 1],
                            layer_type="basic", out_features=["stage2", "stage3", "stage4"])
    cfg = RTDetrConfig(backbone_config=bb, encoder_in_channels=[32, 64, 128], d_model=32,
                       encoder_hidden_dim=32, decoder_in_channels=[32, 32, 32],
                       encoder_ffn_dim=64, decoder_ffn_dim=64, decoder_layers=1,
                       encoder_attention_heads=2, decoder_attention_heads=2,
                       decoder_n_points=2, num_queries=30, num_denoising=0,
                       id2label=id2label, label2id={v: k for k, v in id2label.items()})
    model = RTDetrForObjectDetection(cfg).eval()
    proc = RTDetrImageProcessor(size={"height": 64, "width": 64})
    return model, proc


FAKE_LABELS = {0: "car", 1: "dog", 2: "person"}   # person id is not torchvision's 1


def test_rtdetr_in_model_choices():
    assert detect.RTDETR in detect.MODEL_CHOICES and detect.RTDETR == "rtdetr_r50vd"
    assert detect.RTDETR_REPO == "PekingU/rtdetr_r50vd"
    assert detect.RTDETR_REVISION == "df939e661d8c52e80608d1ec566561aabd25a4e7"
    assert detect.DEFAULT_MODEL == "resnet50_fpn_v2"


def test_rtdetr_person_id_looked_up_from_config():
    model, _ = _tiny_rtdetr(FAKE_LABELS)
    assert detect.person_label_id(model.config) == 2
    model, _ = _tiny_rtdetr({0: "person", 1: "dog"})
    assert detect.person_label_id(model.config) == 0
    model, _ = _tiny_rtdetr({0: "car", 1: "dog"})
    with pytest.raises(ValueError):
        detect.person_label_id(model.config)


def test_rtdetr_detect_main_npz(tmp_path, make_dataset, monkeypatch):
    import torch
    from torchvision.io import decode_jpeg, read_file
    # RTDetrDetector sets process-global TF32 flags; restore them after this test
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", torch.backends.cuda.matmul.allow_tf32)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", torch.backends.cudnn.allow_tf32)
    model, proc = _tiny_rtdetr(FAKE_LABELS)
    det = detect.RTDetrDetector(model, proc, "cpu")
    seen = {}
    monkeypatch.setattr(detect, "load_model", lambda dev, name: seen.setdefault(name, (det, None)))
    names = make_dataset(tmp_path, n_seq=1, n_frames=2)
    out = tmp_path / "out"
    assert detect.main(["--data", str(tmp_path), "--seqs", names[0], "--out", str(out),
                        "--device", "cpu", "--model", "rtdetr_r50vd"]) == 0
    assert list(seen) == ["rtdetr_r50vd"]
    z = np.load(out / f"{names[0]}.npz")
    assert set(z.files) == {"boxes", "scores", "frame", "n_frames", "ms_per_frame", "model"}
    assert str(z["model"]) == "rtdetr_r50vd"
    assert z["boxes"].dtype == np.float32 and z["boxes"].shape[1:] == (4,)
    assert z["scores"].dtype == np.float32 and z["frame"].dtype == np.int32
    assert int(z["n_frames"]) == 2 and z["ms_per_frame"].dtype == np.float32
    assert z["ms_per_frame"].shape == (2,)
    assert len(z["scores"]) > 0 and (z["scores"] > detect.MIN_SCORE).all()   # strict, as transformers
    assert set(np.unique(z["frame"]).tolist()) <= {1, 2}
    b = z["boxes"]   # synthetic frames are 96 x 64
    assert (b[:, 0] >= 0).all() and (b[:, 1] >= 0).all()
    assert (b[:, 2] <= 96).all() and (b[:, 3] <= 64).all()
    assert (b[:, 2] >= b[:, 0]).all() and (b[:, 3] >= b[:, 1]).all()
    # exactly the post-processed person (id 2) rows, none of label 1 (torchvision's person id)
    files = sorted((tmp_path / names[0] / "img1").glob("*.jpg"))
    n_other = 0
    for t, p in enumerate(files, start=1):
        img = decode_jpeg(read_file(str(p)))
        with torch.inference_mode():
            raw = model(**proc(images=img, return_tensors="pt"))
        r = proc.post_process_object_detection(raw, threshold=detect.MIN_SCORE,
                                               target_sizes=[(64, 96)])[0]
        keep = r["labels"] == 2
        n_other += int((r["labels"] == 1).sum())
        want_s = r["scores"][keep].numpy()
        np.testing.assert_array_equal(z["scores"][z["frame"] == t], want_s.astype(np.float32))
        want_b = r["boxes"][keep].numpy()
        want_b[:, 0::2] = want_b[:, 0::2].clip(0, 96)
        want_b[:, 1::2] = want_b[:, 1::2].clip(0, 64)
        np.testing.assert_array_equal(z["boxes"][z["frame"] == t], want_b.astype(np.float32))
    assert n_other > 0   # label 1 detections existed and were dropped


def test_rtdetr_tf32_off_and_fp32(monkeypatch):
    import torch
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", True)
    model, proc = _tiny_rtdetr(FAKE_LABELS)
    det = detect.RTDetrDetector(model, proc, "cpu")
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False
    assert all(p.dtype == torch.float32 for p in det.model.parameters())


def test_rtdetr_docs_state_strict_score_threshold():
    """transformers' post_process_object_detection keeps score > threshold (strict); the docs say so."""
    doc = " ".join(detect.__doc__.split())
    assert "scores > MIN_SCORE" in doc and "strict" in doc and ">= MIN_SCORE" not in doc
    cls = " ".join((detect.RTDetrDetector.__doc__ or "").split())
    assert "> MIN_SCORE" in cls and ">=" not in cls
