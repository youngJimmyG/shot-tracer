"""Turn a detected flight into a finished tracer path: back to the release, on to the rim."""
import numpy as np

from .arc import fit_path
from .path import ShotPath, ShotStats
from .probe import focal_px
from .probe import ClipInfo
from .proxy import proxy_size
from .shots import Flight
from .track import Observation, track

TRACK_EDGE = 960
BACK_SECONDS = 1.0      # how far before the first detection to look for the release
FWD_SECONDS = 1.5       # how far after the last detection to look for the rim


STALL = 0.35           # a step under this share of the flight's speed = caught by the net


def cut_at_net(flight_points, after: list[Observation]) -> list[Observation]:
    """Keep the tracked points after the flight up to where the ball suddenly slows down:
    that's the net catching it at the rim. Anything later is the ball dropping out."""
    pts = [(t, x, y) for t, x, y, _ in flight_points[-6:]]
    speeds = [np.hypot(b[1] - a[1], b[2] - a[2]) / (b[0] - a[0])
              for a, b in zip(pts, pts[1:]) if b[0] > a[0]]
    if not speeds:
        return after
    flight_speed = float(np.median(speeds))
    kept: list[Observation] = []
    last = pts[-1]
    for o in after:
        dt = o.t - last[0]
        if dt <= 0:
            continue
        kept.append(o)
        if np.hypot(o.x - last[1], o.y - last[2]) / dt < STALL * flight_speed:
            break
        last = (o.t, o.x, o.y)
    return kept


RELEASE_TOL = 0.02     # fraction of frame: off the flight curve by more = still in the hands


def cut_at_release(flight_points, before: list[Observation]) -> list[Observation]:
    """Of the tracked points before the flight, keep only those still on the flight's curve
    (walking back from the flight). The first one that strays is the ball in the shooter's
    hands, so the tracer starts at the release, not during the shooting motion."""
    pts = flight_points[:8]
    if len(pts) < 3 or not before:
        return before
    ts = np.array([p[0] for p in pts])
    deg = 2 if len(pts) >= 4 else 1
    cx = np.polyfit(ts, [p[1] for p in pts], deg)
    cy = np.polyfit(ts, [p[2] for p in pts], deg)
    kept: list[Observation] = []
    for o in sorted(before, key=lambda o: -o.t):
        if np.hypot(o.x - np.polyval(cx, o.t), o.y - np.polyval(cy, o.t)) > RELEASE_TOL:
            break
        kept.append(o)
    return sorted(kept, key=lambda o: o.t)


def trace_shot(info: ClipInfo, flight: Flight) -> ShotPath:
    W, _ = proxy_size(info, TRACK_EDGE)
    t0, x0, y0, w0 = flight.points[0]
    t1, x1, y1, w1 = flight.points[-1]
    before = track(info, t0, (x0, y0), backward=True, max_seconds=BACK_SECONDS,
                   long_edge=TRACK_EDGE, seed_r=max(2.0, w0 * W / 2))
    after = track(info, t1, (x1, y1), max_seconds=FWD_SECONDS,
                  long_edge=TRACK_EDGE, seed_r=max(2.0, w1 * W / 2))
    # the detector's own points win; the tracker only adds what lies outside the flight
    obs = [Observation(t, x, y) for t, x, y, _ in flight.points]
    obs += cut_at_release(flight.points, [o for o in before if o.t < t0 - 1e-3])
    obs += cut_at_net(flight.points, [o for o in after if o.t > t1 + 1e-3])
    obs.sort(key=lambda o: o.t)
    return fit_path(obs, fps=info.avg_fps or 30, extend=0.0)


AFTER_SECONDS = 0.6     # how long to follow the ball past the rim to tell a bucket from a miss


def shot_stats(info: ClipInfo, flight: Flight, path: ShotPath, pose_model, frames=None) -> ShotStats | None:
    """Measure a traced shot. Never raises: whatever can't be measured is left out."""
    from .shooter import find_shooter
    from .stats import measure
    if not path.points:
        return None
    try:
        W, H = proxy_size(info, TRACK_EDGE)
        end = path.points[-1]
        w_end = flight.points[-1][3]
        after = track(info, end.t, (end.x, end.y), max_seconds=AFTER_SECONDS, long_edge=TRACK_EDGE,
                      seed_r=max(2.0, w_end * W / 2))
        after = [o for o in after if o.t > end.t + 1e-3]
        ankles = None
        if pose_model is not None:
            try:
                rel = path.points[0]
                ankles = find_shooter(info, path.start_t, (rel.x, rel.y), pose_model)
            except Exception:                      # noqa: BLE001 — a pose failure only costs jump/distance
                ankles = None
        return measure(path, flight.points, ankles, after, (W, H), focal_px(info, (W, H)), frames)
    except Exception:                              # noqa: BLE001 — stats are extras; never break a scan
        return None
