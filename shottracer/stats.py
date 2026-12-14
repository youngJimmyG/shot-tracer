"""Shot stats with the ball as the ruler.

A basketball is 9.4 in across, so its width on screen says how far away it is, once the lens
focal length is known. And a ball in the air falls at 32.17 ft/s². Fitting one 3D flight to
the detector boxes (centers and widths) with that fall rate pins down the focal length, the
flight in feet, and which way is down. The rim end of the tracer is at rim height.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .path import PathPoint, ShotPath, ShotStats
from .probe import DEFAULT_35MM, video_focal_px
from .shooter import AnkleTrack, ankle_rise, feet_at_release, takeoff_feet

G = 32.17                  # ft/s²
BALL_FT = 9.4 / 12         # ball diameter
RIM_BALL_H = 9.6           # ft: ball center where the tracer ends in the net (just under the 10 ft rim)
LEAD_FT = 0.5              # ft: the ball leaves the hands this far in front of the feet
MIN_BOXES = 8
MAX_RMS = 0.012            # × width: a worse fit isn't trusted
F_SLACK = 0.03             # the fit may adjust the lens focal length by this much
SANE = {"distance_ft": (3, 45), "speed_mph": (8, 45), "angle_deg": (20, 75),
        "peak_ft": (10, 30), "jump_in": (0, 48)}


@dataclass
class Flight3D:
    """A ball flight in camera coordinates (feet; x right, y down, z forward)."""
    f_px: float
    p0: np.ndarray
    v0: np.ndarray
    down: np.ndarray
    t0: float
    rms_px: float
    size: tuple[int, int]
    box_scale: float = 1.0     # how much wider the detector's boxes are than the ball

    def position(self, t: float) -> np.ndarray:
        s = t - self.t0
        return self.p0 + self.v0 * s + 0.5 * G * self.down * s * s

    def velocity(self, t: float) -> np.ndarray:
        return self.v0 + G * self.down * (t - self.t0)

    def ray(self, x: float, y: float) -> np.ndarray:
        W, H = self.size
        return np.array([(x * W - W / 2) / self.f_px, (y * H - H / 2) / self.f_px, 1.0])


def _down(a: float, b: float) -> np.ndarray:
    d = np.array([np.sin(a) * np.cos(b), np.cos(a) * np.cos(b), np.sin(b)])
    return d / np.linalg.norm(d)


LEVEL_W = 20.0             # px-equivalent pull toward a phone held level (no roll)
BOX_W = 4.0                # gentle pull toward the usual box size …
BOX_SCALE = 1.12           # … YOLO's boxes run ~12% wider than the ball (measured on 3 real clips)


def _residuals(x, t, u, v, w, size):
    W, H = size
    f = np.exp(x[0])
    p0, v0, d = x[1:4], x[4:7], _down(x[7], x[8])
    k = np.exp(x[9])                     # detector boxes run this much wider than the ball
    P = p0 + v0 * t[:, None] + 0.5 * G * d * (t[:, None] ** 2)
    Z = np.maximum(P[:, 2], 0.5)
    return np.concatenate([W / 2 + f * P[:, 0] / Z - u, H / 2 + f * P[:, 1] / Z - v,
                           k * f * BALL_FT / Z - w, [LEVEL_W * d[0], BOX_W * (x[9] - np.log(BOX_SCALE))]])


def default_focal_px(size: tuple[int, int]) -> float:
    return video_focal_px(DEFAULT_35MM, size)


def fit_flight(boxes: list[tuple[float, float, float, float]], size: tuple[int, int],
               f_px: float | None = None) -> Flight3D | None:
    """One 3D ballistic flight through the boxes (t, x, y, width; normalized display coords).
    The ball's width gives its distance only through the lens focal length, which the ball
    alone can't pin down, so it comes from the clip (or the iPhone main camera)."""
    if len(boxes) < MIN_BOXES:
        return None
    W, H = size
    b = np.array(sorted(boxes))
    t0 = b[0, 0]
    t = b[:, 0] - t0
    u, v, w = b[:, 1] * W, b[:, 2] * H, np.maximum(b[:, 3] * W, 1.0)
    f_px = f_px or default_focal_px(size)
    best = None
    for f in (f_px,):
        Z = BOX_SCALE * f * BALL_FT / w                         # rough 3D points from this guess
        P = np.stack([(u - W / 2) * Z / f, (v - H / 2) * Z / f, Z], 1)
        c = [np.polyfit(t, P[:, i], 2) for i in range(3)]
        p0 = np.array([ci[2] for ci in c])
        v0 = np.array([ci[1] for ci in c])
        a = np.array([2 * ci[0] for ci in c])
        d = a / np.linalg.norm(a) if np.linalg.norm(a) > 1e-6 else np.array([0, 1.0, 0])
        if d[1] < 0:
            d = np.array([0, 1.0, 0])
        x0 = np.concatenate([[np.log(f)], p0, v0, [np.arctan2(d[0], d[1]), np.arcsin(np.clip(d[2], -1, 1)), np.log(BOX_SCALE)]])
        try:
            lo = np.full(10, -np.inf)
            hi = np.full(10, np.inf)
            lo[9], hi[9] = np.log(0.7), np.log(1.6)
            lo[0], hi[0] = np.log(f_px * (1 - F_SLACK)), np.log(f_px * (1 + F_SLACK))
            x0[0] = np.clip(x0[0], lo[0] + 1e-6, hi[0] - 1e-6)
            r = least_squares(_residuals, x0, args=(t, u, v, w, size), loss="soft_l1",
                              f_scale=2.0, max_nfev=600, bounds=(lo, hi))
        except ValueError:
            continue
        rms = float(np.sqrt(np.mean(r.fun[:-2] ** 2)))
        if best is None or rms < best[0]:
            best = (rms, r.x)
    if best is None:
        return None
    rms, x = best
    return Flight3D(float(np.exp(x[0])), x[1:4], x[4:7], _down(x[7], x[8]), float(t0), rms, size,
                    float(np.exp(x[9])))


AFTER_WINDOW = 0.8         # s after the rim to look for where the ball went
BOUNCE_WINDOW = 0.35       # s: a rim bounce shows up this soon


def bucket_or_miss(rim: PathPoint, after, ball_w: float, size: tuple[int, int]) -> str | None:
    """From where the ball goes after the tracer ends at the rim: down through the net is a
    bucket; back up or off to the side soon after is a miss; anything else is unsure.
    after: points with t, x, y (normalized). ball_w: share of the frame width."""
    W, H = size
    w = ball_w * W
    pts = sorted(((o.t - rim.t, (o.x - rim.x) * W, (o.y - rim.y) * H) for o in after
                  if 0 < o.t - rim.t <= AFTER_WINDOW), key=lambda p: p[0])
    if len(pts) < 2 or w <= 0:
        return None
    for dt, dx, dy in pts:
        if dy >= 1.5 * w:
            return "bucket" if abs(dx) <= 1.5 * w else None
        if dt <= BOUNCE_WINDOW and (dy <= -1.0 * w or abs(dx) >= 2.5 * w):
            return "miss"
    return None


def moving_boxes(frames, rim: PathPoint, ball_w: float, size: tuple[int, int]) -> list[PathPoint]:
    """Detector boxes near and under the rim in the moments after it, leaving out balls that
    sit still (spares on the floor or in a rack)."""
    W, H = size
    w = ball_w * W
    near = [(fd.t, x, y) for fd in frames if 0 < fd.t - rim.t <= AFTER_WINDOW
            for x, y, _bw, _c in fd.boxes
            if abs(x - rim.x) * W <= 3 * w and (y - rim.y) * H >= -3 * w]
    out = []
    for t, x, y in near:
        still = any(abs(t2 - t) >= 0.2 and abs(x2 - x) * W < 2 and abs(y2 - y) * H < 2 for t2, x2, y2 in near)
        if not still:
            out.append(PathPoint(t, x, y, "detected"))
    return out


RIM_DROP = 0.9             # a tracer that reached the rim has dropped from the top at least this share of the rise


def reaches_rim(path: ShotPath) -> bool:
    """Whether the tracer got down to the rim: the rim is far down the arc, so the ball has
    dropped from the top at least about as far as it rose. A tracer that lost the ball just
    past the top hasn't."""
    if len(path.points) < 2:
        return False
    top = min(q.y for q in path.points)
    rise = path.points[0].y - top
    return path.points[-1].y - top >= RIM_DROP * max(rise, 0.0)


def _sane(name: str, value):
    if value is None:
        return None
    lo, hi = SANE[name]
    return float(value) if lo <= value <= hi else None


def measure(path: ShotPath, boxes, ankles: AnkleTrack | None, after, size: tuple[int, int],
            f_px: float | None = None, frames=None) -> ShotStats:
    release_t, rim_t = path.start_t, path.end_t
    st = ShotStats(method="ball", release_t=release_t, apex_t=(release_t + rim_t) / 2, rim_t=rim_t, feet=None)
    W, _ = size
    in_flight = [bx for bx in boxes if release_t - 1e-6 <= bx[0] <= rim_t + 1e-6]
    widths = [bx[3] for bx in in_flight[-6:]]
    at_rim = reaches_rim(path)
    if path.points and widths and at_rim:
        w = float(np.median(widths))
        seen = list(after or []) + (moving_boxes(frames, path.points[-1], w, size) if frames else [])
        st.result = bucket_or_miss(path.points[-1], seen, w, size)
    fl = fit_flight(in_flight, size, f_px)
    if fl is None or fl.rms_px > MAX_RMS * W:
        return st
    up = -fl.down
    rim_c = fl.position(rim_t)
    height = lambda t: RIM_BALL_H + (fl.position(t) - rim_c) @ up    # noqa: E731
    t_apex = fl.t0 + (fl.v0 @ up) / G
    st.apex_t = float(np.clip(t_apex, release_t, rim_t))
    st.peak_ft = _sane("peak_ft", height(t_apex))
    v = fl.velocity(release_t)
    vz = v @ up
    vh = np.linalg.norm(v - vz * up)
    st.angle_deg = _sane("angle_deg", np.degrees(np.arctan2(vz, vh)))
    st.speed_mph = _sane("speed_mph", np.linalg.norm(v) * 3600 / 5280)
    if ankles is None:
        return st
    feet = takeoff_feet(ankles)
    if feet is None:
        return st
    st.feet = feet_at_release(ankles) or feet          # where the pills go: by the feet as it's shot
    # distance: how far the ball travelled over the floor from release to rim (the fit pins
    # this down well), plus the ball leaving just in front of the body
    d = rim_c - fl.position(release_t)
    if at_rim:                                       # otherwise we don't know where the rim is
        st.distance_ft = _sane("distance_ft", np.linalg.norm(d - (d @ up) * up) + LEAD_FT)
    rise = ankle_rise(ankles)
    if rise is not None:
        # the shooter is right under the ball at release, so the ball's distance from the
        # camera there sets the feet's scale: pixels per foot = focal / distance
        depth = float(fl.position(release_t)[2])
        tilt = abs(float(up @ np.array([0.0, -1.0, 0.0])))       # 1 when the phone is level
        if depth > 0 and tilt > 0.3:
            st.jump_in = _sane("jump_in", rise * fl.size[1] * depth / fl.f_px / tilt * 12)
    return st


def label(s: ShotStats) -> dict[str, str]:
    """The pill texts, only for values that are known and sane."""
    out = {}
    j = _sane("jump_in", s.jump_in)
    d = _sane("distance_ft", s.distance_ft)
    a = _sane("angle_deg", s.angle_deg)
    v = _sane("speed_mph", s.speed_mph)
    p = _sane("peak_ft", s.peak_ft)
    if j is not None:
        out["jump"] = f"↑ {round(j)}″ jump"
    if d is not None:
        out["dist"] = f"{round(d)} ft"
    if a is not None:
        out["angle"] = f"{round(a)}°"
    if v is not None:
        out["speed"] = f"{round(v)} mph"
    if p is not None:
        out["peak"] = f"peak {round(p)} ft"
    if s.result in ("bucket", "miss"):
        out["result"] = "Bucket" if s.result == "bucket" else "Miss"
    return out
