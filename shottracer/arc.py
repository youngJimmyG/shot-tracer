"""Turn tracker observations into a clean, evenly-timed flight path.

Everything is local in time: where the ball was seen, the path is a smoothed version of
what was seen; where it was hidden, the path is the arc through the flight just before
and after. A bounce at the rim therefore can't bend the earlier flight.
"""
import numpy as np

from .path import PathPoint, ShotPath
from .track import Observation

EXTEND_AFTER = 0.3   # seconds of arc drawn past the last sighting (cap 0.5)
MIN_OBS = 4
MARGIN = 0.1         # path may run this far outside the frame before it is cut
SMOOTH_WIN = 0.4     # ± seconds of detections used to smooth each point
FILL_WIN = 0.35      # seconds of flight on each side of a gap used to fill it
KEEP_LAST = 2       # final detections are never treated as outliers
OUTLIER = 0.012      # fraction of frame: a detection this far off its neighbors is dropped


def _local_fit(ts, xs, ys, t, win, min_pts=4):
    """Quadratic (or line, if few points) through samples within ±win of t, evaluated at t."""
    m = np.abs(ts - t) <= win
    while m.sum() < min_pts and win < 2.0:
        win *= 1.5
        m = np.abs(ts - t) <= win
    if m.sum() < 2:
        i = int(np.argmin(np.abs(ts - t)))
        return float(xs[i]), float(ys[i])
    deg = 2 if m.sum() >= 4 else 1
    cx = np.polyfit(ts[m], xs[m], deg)
    cy = np.polyfit(ts[m], ys[m], deg)
    return float(np.polyval(cx, t)), float(np.polyval(cy, t))


def _drop_outliers(ts, xs, ys):
    keep = np.ones(len(ts), bool)
    for i in range(len(ts) - KEEP_LAST):     # the last points are where the ball ended: keep them
        others = keep.copy()
        others[i] = False
        if others.sum() < 3:
            continue
        x, y = _local_fit(ts[others], xs[others], ys[others], ts[i], SMOOTH_WIN)
        if np.hypot(xs[i] - x, ys[i] - y) > OUTLIER:
            keep[i] = False
    return keep


def _fill(ts, xs, ys, t):
    """Position at a time with no detection: arc through the flight just before and after
    the gap (FILL_WIN on each side), nothing further away."""
    before, after = ts[ts < t], ts[ts > t]
    g0 = before[-1] if len(before) else t
    g1 = after[0] if len(after) else t
    sel = ((ts >= g0 - FILL_WIN) & (ts <= g0)) | ((ts >= g1) & (ts <= g1 + FILL_WIN))
    n = int(sel.sum())
    if n < 2:
        i = int(np.argmin(np.abs(ts - t)))
        return float(xs[i]), float(ys[i])
    deg = 2 if n >= 4 else 1
    cx = np.polyfit(ts[sel], xs[sel], deg)
    cy = np.polyfit(ts[sel], ys[sel], deg)
    return float(np.polyval(cx, t)), float(np.polyval(cy, t))


def fit_path(obs: list[Observation], fps: float, extend: float = EXTEND_AFTER) -> ShotPath:
    if len(obs) < MIN_OBS:
        return ShotPath(start_t=obs[0].t if obs else 0.0, end_t=obs[-1].t if obs else 0.0, points=[])
    ts = np.array([o.t for o in obs])
    xs = np.array([o.x for o in obs])
    ys = np.array([o.y for o in obs])
    keep = _drop_outliers(ts, xs, ys)
    ts, xs, ys = ts[keep], xs[keep], ys[keep]
    dt = 1.0 / fps
    t_start, t_last = ts[0], ts[-1]
    grid = t_start + dt * np.arange(int(np.floor((t_last + extend - t_start) / dt + 1e-6)) + 1)
    tail = ts >= t_last - FILL_WIN          # one curve for everything past the last sighting
    tdeg = 2 if tail.sum() >= 4 else 1
    tcx, tcy = np.polyfit(ts[tail], xs[tail], tdeg), np.polyfit(ts[tail], ys[tail], tdeg)
    lx, ly = _local_fit(ts, xs, ys, t_last, SMOOTH_WIN)
    ox, oy = lx - np.polyval(tcx, t_last), ly - np.polyval(tcy, t_last)   # join without a step
    pts: list[PathPoint] = []
    for t in grid:
        if np.any(np.abs(ts - t) <= 0.6 * dt):
            x, y = _local_fit(ts, xs, ys, t, SMOOTH_WIN)
            src = "detected"
        elif t > t_last:
            x, y = float(np.polyval(tcx, t) + ox), float(np.polyval(tcy, t) + oy)
            src = "fitted"
        else:
            x, y = _fill(ts, xs, ys, t)
            src = "fitted"
        if t > t_last and not (-MARGIN <= x <= 1 + MARGIN and -MARGIN <= y <= 1 + MARGIN):
            break           # extension ran out of the picture: stop. Inside the flight, points
                            # above the frame stay (a high arc goes out over the top and back)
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
