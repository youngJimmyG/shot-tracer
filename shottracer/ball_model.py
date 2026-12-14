"""Find the ball in every frame with a trained detector.

The model is any callable image → [(cx, cy, w, conf)] in pixels, so the general-purpose
YOLO model used now can be swapped for a basketball-specific or Core ML one later.
"""
import os
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .probe import ClipInfo
from .proxy import iter_proxy

Box = tuple[float, float, float, float]          # cx, cy, width (display-normalized), confidence
BallModel = Callable[[np.ndarray], list[tuple[float, float, float, float]]]
SPORTS_BALL = 32                                  # COCO class
SCAN_EDGE = 960


@dataclass
class FrameDets:
    t: float
    boxes: list[Box] = field(default_factory=list)


def pick_device() -> str:
    """Apple GPU on the Mac mini, CUDA if present, else CPU."""
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def yolo_model(weights: str | None = None, conf: float = 0.1) -> BallModel:
    """Ultralytics YOLO (official COCO weights), 'sports ball' only."""
    from ultralytics import YOLO          # heavy import: only when a real model is wanted
    m = YOLO(weights or os.environ.get("SHOTTRACER_MODEL", "yolo11s.pt"))
    device = pick_device()

    def run(img: np.ndarray):
        r = m.predict(img, imgsz=SCAN_EDGE, conf=conf, classes=[SPORTS_BALL], device=device, verbose=False)[0]
        return [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], c)
                for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
    return run


def scan(info: ClipInfo, model: BallModel,
         progress: Callable[[float], None] | None = None) -> list[FrameDets]:
    """Detector boxes for the whole clip: every frame up to 30 fps, every other frame above."""
    step = 2 if info.avg_fps > 30 else 1
    out: list[FrameDets] = []
    for k, f in enumerate(iter_proxy(info, long_edge=SCAN_EDGE)):
        if k % step:
            continue
        h, w = f.image.shape[:2]
        boxes = [(float(cx / w), float(cy / h), float(bw / w), float(c)) for cx, cy, bw, c in model(f.image)]
        out.append(FrameDets(f.t, boxes))
        if progress and info.duration > 0:
            progress(min(0.999, f.t / info.duration))
    if progress:
        progress(1.0)
    return out
