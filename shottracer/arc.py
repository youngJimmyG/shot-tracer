"""Turn tracker observations into a clean, evenly-timed flight path."""
import numpy as np
from scipy.signal import savgol_filter

from .path import PathPoint, ShotPath
from .track import Observation

EXTEND_AFTER = 0.3   # seconds of fitted arc drawn past the last sighting (cap 0.5)
MIN_OBS = 4
NOISE_RMS = 0.006   # leftover wobble below this (fraction of frame) is treated as noise
MARGIN = 0.1         # path may run this far outside the frame before it is cut


def _robust_quadratic(ts, vs):
    keep = np.ones(len(ts), bool)
    for _ in range(2):
        c = np.polyfit(ts[keep], vs[keep], 2)
        res = np.abs(np.polyval(c, ts) - vs)
        med = np.median(res[keep]) + 1e-4
        keep = res <= 3 * med
    return np.polyfit(ts[keep], vs[keep], 2), keep


def fit_path(obs: list[Observation], fps: float) -> ShotPath:
    if len(obs) < MIN_OBS:
        return ShotPath(start_t=obs[0].t if obs else 0.0, end_t=obs[-1].t if obs else 0.0, points=[])
    ts = np.array([o.t for o in obs])
    xs = np.array([o.x for o in obs])
    ys = np.array([o.y for o in obs])
    cx, kx = _robust_quadratic(ts, xs)
    cy, ky = _robust_quadratic(ts, ys)
    good = kx & ky
    # smoothed deviation from the fitted arc, at the good detections
    rx = xs[good] - np.polyval(cx, ts[good])
    ry = ys[good] - np.polyval(cy, ts[good])
    if max(np.sqrt(np.mean(rx ** 2)), np.sqrt(np.mean(ry ** 2))) < NOISE_RMS:
        rx, ry = np.zeros_like(rx), np.zeros_like(ry)   # just noise: the arc is the path
    elif len(rx) >= 7:
        win = min(15, len(rx) if len(rx) % 2 else len(rx) - 1)
        rx, ry = savgol_filter(rx, win, 2), savgol_filter(ry, win, 2)
    dt = 1.0 / fps
    t_start, t_last = ts[0], ts[-1]
    grid = t_start + dt * np.arange(int(np.floor((t_last + EXTEND_AFTER - t_start) / dt + 1e-6)) + 1)
    gts = ts[good]
    pts: list[PathPoint] = []
    for t in grid:
        x, y = float(np.polyval(cx, t)), float(np.polyval(cy, t))
        near = np.abs(gts - t) <= 0.6 * dt if len(gts) else np.array([], bool)
        if near.any():
            i = int(np.argmax(near))
            x += float(rx[i])
            y += float(ry[i])
            src = "detected"
        else:
            src = "fitted"
        if not (-MARGIN <= x <= 1 + MARGIN and -MARGIN <= y <= 1 + MARGIN):
            if t > t_last:
                break
            continue
        pts.append(PathPoint(round(float(t), 6), x, y, src))
    if not pts:
        return ShotPath(start_t=float(t_start), end_t=float(t_last), points=[])
    return ShotPath(start_t=pts[0].t, end_t=pts[-1].t, points=pts)


def trim(p: ShotPath, start_t: float, end_t: float) -> ShotPath:
    pts = [q for q in p.points if start_t - 1e-9 <= q.t <= end_t + 1e-9]
    if not pts:
        return ShotPath(start_t=start_t, end_t=end_t, points=[], style=p.style)
    return ShotPath(start_t=pts[0].t, end_t=pts[-1].t, points=pts, style=p.style,
                    version=p.version, sport=p.sport)
