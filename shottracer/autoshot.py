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


CORE_DROP = 0.12      # the top of the arc: within this share of the frame height of its highest point
EDGE_WINDOW = 0.3     # s: an end point is judged against the arc's points this close to it


def trim_flight(points) -> tuple[int, int]:
    """First and last index of the free flight within a detector flight: the detector can
    also see the ball in the shooter's hands before the release and falling or rolling away
    after the net. Grow outward from the top of the arc while the points stay on its curve;
    going forward, stop at the net (the ball suddenly slows)."""
    n = len(points)
    if n < 6:
        return 0, n - 1
    ys = np.array([p[2] for p in points])
    top = float(ys.min())
    core = [i for i in range(n) if ys[i] <= top + CORE_DROP]
    a, b = core[0], core[-1]
    while b - a + 1 < 5 and (a > 0 or b < n - 1):
        a, b = max(0, a - 1), min(n - 1, b + 1)

    def off_curve(lo, hi, i):
        """How far point i is from the curve through the accepted points within 0.3 s of it
        (0 when there are too few to judge, e.g. the ball was just out over the top)."""
        t_i = points[i][0]
        seg = [p for p in points[lo:hi + 1] if abs(p[0] - t_i) <= EDGE_WINDOW][:8] if i < lo else \
              [p for p in points[lo:hi + 1] if abs(p[0] - t_i) <= EDGE_WINDOW][-8:]
        if len(seg) < 4:
            return 0.0
        ts = np.array([p[0] for p in seg])
        deg = 2 if len(seg) >= 4 else 1
        cx = np.polyfit(ts, [p[1] for p in seg], deg)
        cy = np.polyfit(ts, [p[2] for p in seg], deg)
        t, x, y = points[i][:3]
        return float(np.hypot(x - np.polyval(cx, t), y - np.polyval(cy, t)))

    while a > 0 and off_curve(a, b, a - 1) <= RELEASE_TOL:
        a -= 1
    speeds = []
    while b < n - 1:
        (t0, x0, y0), (t1, x1, y1) = points[b][:3], points[b + 1][:3]
        if t1 <= t0:
            b += 1
            continue
        v = np.hypot(x1 - x0, y1 - y0) / (t1 - t0)
        recent = speeds[-6:] or [v]
        if v < STALL * float(np.median(recent)):
            b += 1                              # the net has it: keep this point, then stop
            break
        if off_curve(a, b, b + 1) > 2 * RELEASE_TOL:
            break
        speeds.append(v)
        b += 1
    return a, b


def trace_shot(info: ClipInfo, flight: Flight) -> ShotPath:
    W, _ = proxy_size(info, TRACK_EDGE)
    a, b = trim_flight(flight.points)
    caught = b < len(flight.points) - 1            # the detector already saw it stop in the net
    flight = Flight(flight.points[a:b + 1])
    t0, x0, y0, w0 = flight.points[0]
    t1, x1, y1, w1 = flight.points[-1]
    before = track(info, t0, (x0, y0), backward=True, max_seconds=BACK_SECONDS,
                   long_edge=TRACK_EDGE, seed_r=max(2.0, w0 * W / 2))
    after = [] if caught else track(info, t1, (x1, y1), max_seconds=FWD_SECONDS,
                                    long_edge=TRACK_EDGE, seed_r=max(2.0, w1 * W / 2))
    # the detector's own points win; the tracker only adds what lies outside the flight
    obs = [Observation(t, x, y) for t, x, y, _ in flight.points]
    obs += cut_at_release(flight.points, [o for o in before if o.t < t0 - 1e-3])
    if not caught:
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


RIM_AGREE = 0.03       # share of the frame: shot ends this close together = the same rim
RIM_PASS = 0.02        # a longer tracer that passes this close to that rim spot gets cut there


def snap_to_rim(paths: list[ShotPath]) -> list[ShotPath]:
    """With the camera still, every shot ends at the same rim. When at least two tracers end
    at the same spot, a tracer that runs on past that spot (the detector kept seeing the ball
    after it dropped through) is cut where it passes it on the way down."""
    import dataclasses
    ends = [p.points[-1] for p in paths if p.points]
    rim = None
    best = 1
    for e in ends:
        near = [f for f in ends if np.hypot(f.x - e.x, f.y - e.y) <= RIM_AGREE]
        if len(near) > best:
            best = len(near)
            rim = (float(np.median([f.x for f in near])), float(np.median([f.y for f in near])))
    if rim is None:
        return paths
    out = []
    for p in paths:
        if not p.points or np.hypot(p.points[-1].x - rim[0], p.points[-1].y - rim[1]) <= RIM_AGREE:
            out.append(p)
            continue
        top = min(range(len(p.points)), key=lambda i: p.points[i].y)
        after = range(top, len(p.points))
        k = min(after, key=lambda i: np.hypot(p.points[i].x - rim[0], p.points[i].y - rim[1]))
        if np.hypot(p.points[k].x - rim[0], p.points[k].y - rim[1]) > RIM_PASS or k == len(p.points) - 1:
            out.append(p)
            continue
        out.append(dataclasses.replace(p, points=p.points[:k + 1], end_t=p.points[k].t))
    return out
