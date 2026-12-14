"""Follow the tapped ball forward through the clip."""
from dataclasses import dataclass

import numpy as np

from .detect import (BlobDetector, ColorDetector, Detector, sample_color, sample_matching_color,
                     sample_tap_color)
from .probe import ClipInfo
from .proxy import iter_proxy

SEED_RADIUS = 0.06      # fraction of frame width: how far a tap may be from the ball
LOST_AFTER = 0.75       # seconds without a detection before giving up


@dataclass
class Observation:
    t: float
    x: float   # normalized display coords
    y: float


def _predict(hist: list[tuple[float, float, float]], t: float) -> tuple[float, float, float, float, float]:
    """Predicted (x, y) at t, speed (px/s) and velocity (vx, vy) from recent (t, x, y) history."""
    if len(hist) == 1:
        return hist[0][1], hist[0][2], 0.0, 0.0, 0.0
    pts = np.array(hist[-8:])
    ts, xs, ys = pts[:, 0], pts[:, 1], pts[:, 2]
    deg = 2 if len(pts) >= 4 else 1
    px, py = np.polyfit(ts, xs, deg), np.polyfit(ts, ys, deg)
    vx, vy = np.polyval(np.polyder(px), t), np.polyval(np.polyder(py), t)
    return float(np.polyval(px, t)), float(np.polyval(py, t)), float(np.hypot(vx, vy)), float(vx), float(vy)


GATE_MAX = 0.15     # fraction of frame width: the search never grows past this


def search_radius(W: int, n_hist: int, speed: float, since: float) -> float:
    """How far from the predicted spot to look. Wider while the ball is hidden, but capped,
    so a long gap (ball in the net) can't reach a different ball across the court."""
    base = (0.15 if n_hist < 2 else 0.05) * W
    return min(GATE_MAX * W, base + 0.6 * speed * since)


MAX_TURN_COS = 0.8   # a new position must be within ~37° of where the arc says it goes next


STEP_RATIO = (0.3, 2.5)   # a step may be this much shorter/longer than the arc predicts


def consistent_step(dx: float, dy: float, pdx: float, pdy: float) -> bool:
    """Is moving (dx, dy) consistent with the flight, which predicts (pdx, pdy)? Free flight
    doesn't turn around or suddenly leap: a bounce, a pass the other way, or a jump onto a
    hand ends the trace instead of continuing on the wrong thing."""
    n1, n2 = np.hypot(dx, dy), np.hypot(pdx, pdy)
    if max(n1, n2) < 2.0:           # sub-2px steps: too small to judge
        return True
    if n1 < 1e-6 or n2 < 1e-6:
        return False
    if (dx * pdx + dy * pdy) / (n1 * n2) < MAX_TURN_COS:
        return False
    slack = 2.0                     # px of detection noise
    return STEP_RATIO[0] * n2 - slack <= n1 <= STEP_RATIO[1] * n2 + slack


def _seed(det, img, prev, sx, sy, W, learn):
    """The ball under the tap. With learning on, the ball's own color is taken from the
    tap (via an orange blob there if one exists), so dull or split-up balls still count."""
    near = lambda cs: [c for c in cs if np.hypot(c.x - sx, c.y - sy) <= SEED_RADIUS * W]
    dist = lambda c: np.hypot(c.x - sx, c.y - sy)
    blobs = near(det.detect(img, prev, None))
    if not learn:
        return min(blobs, key=dist) if blobs else None
    # (with learning on, the returned candidate carries .ref: the color it was found by)
    if blobs:
        b = min(blobs, key=dist)
        ref = sample_color(img, b.x, b.y, b.r)
    else:
        ref = sample_tap_color(img, sx, sy, 0.015 * W)
    cands = [c for c in near(ColorDetector(ref).detect(img, None, None)) if 2 <= c.r <= 0.08 * W]
    if not cands:
        return None
    best = min(cands, key=dist)
    best.ref = ref
    return best


def track(info: ClipInfo, seed_t: float, seed_xy: tuple[float, float],
          detector: Detector | None = None, max_seconds: float = 4.0,
          long_edge: int = 960, backward: bool = False,
          seed_r: float | None = None) -> list[Observation]:
    """Follow the ball from (seed_t, seed_xy): forward in time, or backward toward the
    release. seed_r (proxy px) says how big the ball is when a detector, not a tap, found it."""
    learn = detector is None          # default: find the ball by orange, then by its own color
    det = detector or BlobDetector()
    hist: list[tuple[float, float, float]] = []
    prev = None
    W = H = None
    half = 0.5 / max(info.avg_fps, 1)
    if backward:
        frames = list(iter_proxy(info, long_edge=long_edge, t0=max(0.0, seed_t - max_seconds),
                                 t1=seed_t + 0.25))
        frames = [f for f in frames if f.t <= seed_t + 0.25][::-1]
    else:
        frames = iter_proxy(info, long_edge=long_edge, t0=max(0.0, seed_t - 0.25), t1=seed_t + max_seconds)
    for f in frames:
        img = f.image
        if W is None:
            H, W = img.shape[:2]
        if (f.t > seed_t + half) if backward else (f.t < seed_t - half):
            prev = img
            continue
        if not hist:
            sx, sy = seed_xy[0] * W, seed_xy[1] * H
            if seed_r and learn:
                c = _seed_from_box(img, sx, sy, seed_r, W)
            else:
                c = _seed(det, img, prev, sx, sy, W, learn)
            if c is None:
                return []
            hist.append((f.t, c.x, c.y))
            radii = [c.r]
            if learn:
                det = ColorDetector(c.ref, require_motion=True)
            prev = img
            continue
        since = abs(f.t - hist[-1][0])
        if since > LOST_AFTER:
            break
        px, py, speed, vx, vy = _predict(hist, f.t)
        gate = search_radius(W, len(hist), speed, since)
        # whole-frame detect: cropping to the gate can cut a merged blob and hide the merge
        med = float(np.median(radii[-5:]))  # recent size: the ball shrinks as it flies away
        # much bigger than usual = merged with something; much smaller = a fragment
        hi = 1.8 if len(radii) < 3 else 1.3   # the tap's size can be a fragment; learn it first
        lt, lx, ly = hist[-1]
        cands = [c for c in det.detect(img, prev, None)
                 if np.hypot(c.x - px, c.y - py) <= gate and 0.5 * med <= c.r <= hi * med
                 and (len(hist) < 3 or consistent_step(c.x - lx, c.y - ly, px - lx, py - ly))]
        if cands:
            c = max(cands, key=lambda c: c.score / (1.0 + np.hypot(c.x - px, c.y - py) / gate))
            hist.append((f.t, c.x, c.y))
            radii.append(c.r)
            if learn:
                det.update(sample_matching_color(img, c.x, c.y, c.r, det.ref, det.tol))
        prev = img
    hist.sort()
    return [Observation(t, x / W, y / H) for t, x, y in hist]


def _seed_from_box(img, sx, sy, r, W):
    """Seed from a detector box: learn the color inside it, take the matching blob there."""
    ref = sample_tap_color(img, sx, sy, 0.8 * r)
    near = [c for c in ColorDetector(ref).detect(img, None, None)
            if np.hypot(c.x - sx, c.y - sy) <= max(2 * r, 0.02 * W) and 0.4 * r <= c.r <= 2.5 * r]
    if not near:
        return None
    best = min(near, key=lambda c: np.hypot(c.x - sx, c.y - sy))
    best.ref = ref
    return best
