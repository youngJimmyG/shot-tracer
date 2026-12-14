"""Follow the tapped ball forward through the clip."""
from dataclasses import dataclass

import numpy as np

from .detect import BlobDetector, Detector
from .probe import ClipInfo
from .proxy import iter_proxy

SEED_RADIUS = 0.06      # fraction of frame width: how far a tap may be from the ball
LOST_AFTER = 0.75       # seconds without a detection before giving up


@dataclass
class Observation:
    t: float
    x: float   # normalized display coords
    y: float


def _predict(hist: list[tuple[float, float, float]], t: float) -> tuple[float, float, float]:
    """Predicted (x, y) at t and speed (px/s) from recent (t, x, y) history."""
    if len(hist) == 1:
        return hist[0][1], hist[0][2], 0.0
    pts = np.array(hist[-8:])
    ts, xs, ys = pts[:, 0], pts[:, 1], pts[:, 2]
    deg = 2 if len(pts) >= 4 else 1
    px, py = np.polyfit(ts, xs, deg), np.polyfit(ts, ys, deg)
    vx, vy = np.polyval(np.polyder(px), t), np.polyval(np.polyder(py), t)
    return float(np.polyval(px, t)), float(np.polyval(py, t)), float(np.hypot(vx, vy))


def track(info: ClipInfo, seed_t: float, seed_xy: tuple[float, float],
          detector: Detector | None = None, max_seconds: float = 4.0,
          long_edge: int = 960) -> list[Observation]:
    det = detector or BlobDetector()
    hist: list[tuple[float, float, float]] = []
    prev = None
    W = H = None
    start = max(0.0, seed_t - 0.25)
    for f in iter_proxy(info, long_edge=long_edge, t0=start, t1=seed_t + max_seconds):
        img = f.image
        if W is None:
            H, W = img.shape[:2]
        if f.t < seed_t - 0.5 / max(info.avg_fps, 1):
            prev = img
            continue
        if not hist:
            sx, sy = seed_xy[0] * W, seed_xy[1] * H
            cands = det.detect(img, prev, None)
            near = [c for c in cands if np.hypot(c.x - sx, c.y - sy) <= SEED_RADIUS * W]
            if not near:
                return []
            c = min(near, key=lambda c: np.hypot(c.x - sx, c.y - sy))
            hist.append((f.t, c.x, c.y))
            radii = [c.r]
            prev = img
            continue
        if f.t - hist[-1][0] > LOST_AFTER:
            break
        px, py, speed = _predict(hist, f.t)
        since = f.t - hist[-1][0]
        gate = (0.15 if len(hist) < 2 else 0.05) * W + 0.6 * speed * since
        # whole-frame detect: cropping to the gate can cut a merged blob and hide the merge
        med = float(np.median(radii[-5:]))  # recent size: the ball shrinks as it flies away
        # much bigger than usual = merged with something; much smaller = a fragment
        cands = [c for c in det.detect(img, prev, None)
                 if np.hypot(c.x - px, c.y - py) <= gate and 0.5 * med <= c.r <= 1.3 * med]
        if cands:
            c = max(cands, key=lambda c: c.score / (1.0 + np.hypot(c.x - px, c.y - py) / gate))
            hist.append((f.t, c.x, c.y))
            radii.append(c.r)
        prev = img
    return [Observation(t, x / W, y / H) for t, x, y in hist]
