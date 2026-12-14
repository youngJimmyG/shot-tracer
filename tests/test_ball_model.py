import os

import pytest

from helpers import orange_center
from shottracer.ball_model import FrameDets, scan
from shottracer.probe import probe

SAMPLE = os.path.join(os.path.dirname(__file__), "..", "samples", "basketball",
                      "hoop-03-behind-shooter-3-shots-hdr.mov")


def fake_model(img):
    """Stands in for the detector: the synthetic ball, in pixels."""
    c = orange_center(img)
    if c is None:
        return []
    h, w = img.shape[:2]
    return [(c[0] * w, c[1] * h, 20.0, 0.9)]


def test_scan_returns_normalized_boxes_per_frame(sdr_clip):
    frames = scan(probe(sdr_clip.path), fake_model)
    assert all(isinstance(f, FrameDets) for f in frames)
    mid = [f for f in frames if 0.6 <= f.t <= 1.9]
    assert mid
    for f in mid:
        assert len(f.boxes) == 1
        x, y, w, conf = f.boxes[0]
        tx, ty = sdr_clip.truth_at(f.t)
        assert abs(x - tx) < 0.02 and abs(y - ty) < 0.02
        assert abs(w - 20 / 360) < 1e-6 and conf == 0.9


def test_scan_uses_every_other_frame_above_30fps(tmp_path):
    from make_synthetic import make_clip
    p = str(tmp_path / "f60.mov")
    truth = make_clip(p, fps=60, duration=2.0)
    frames = scan(probe(p), fake_model)
    assert abs(len(frames) - len(truth["all_times"]) / 2) <= 2


def test_scan_reports_progress(sdr_clip):
    seen = []
    scan(probe(sdr_clip.path), fake_model, progress=seen.append)
    assert seen and seen[-1] == 1.0 and seen == sorted(seen)


@pytest.mark.skipif(not os.path.exists(SAMPLE), reason="sample clip not present")
def test_yolo_model_finds_ball_in_sample():
    pytest.importorskip("ultralytics")
    from shottracer.ball_model import yolo_model
    from shottracer.proxy import iter_proxy
    model = yolo_model()
    f = next(iter_proxy(probe(SAMPLE), long_edge=960, t0=2.6, t1=2.65))
    assert any(conf >= 0.1 for *_, conf in model(f.image))


def test_uses_the_mac_gpu_when_there_is_one(monkeypatch):
    import torch
    from shottracer.ball_model import pick_device
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert pick_device() == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert pick_device() in ("cpu", "cuda:0")
