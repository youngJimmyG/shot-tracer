"""Turn per-frame ball detections into flights, and pick out the shots."""
from dataclasses import dataclass, field

import numpy as np

from .ball_model import FrameDets

MAX_GAP = 0.2         # s: a flight may skip this long without a detection
LINK_DIST = 0.06      # fraction of frame, plus LINK_SPEED * gap
LINK_SPEED = 0.5
MIN_POINTS = 8
MIN_TRAVEL = 0.12     # fraction of frame the ball must move
MAX_TOP = 0.35        # a shot's highest point must be above this (y measured from the top)
MAX_SHOTS = 5
EDGE = 0.08           # a flight this close to an edge may have gone out through it
TOP_EDGE = EDGE
OFF_SCREEN_MAX = 1.5  # s: longest time a ball can be out of view
OVER_TOP_MAX = OFF_SCREEN_MAX
JOIN_TOL = 0.12       # how far the re-entry may be from where the path says it should be
OVER_TOP_DX = 0.35    # how far sideways it can travel while out of view


@dataclass
class Flight:
    points: list[tuple[float, float, float, float]] = field(default_factory=list)  # t, x, y, width

    @property
    def start_t(self) -> float:
        return self.points[0][0]

    @property
    def end_t(self) -> float:
        return self.points[-1][0]

    @property
    def top(self) -> float:
        return min(p[2] for p in self.points)

    @property
    def travel(self) -> float:
        xs = [p[1] for p in self.points]
        ys = [p[2] for p in self.points]
        return float(np.hypot(max(xs) - min(xs), max(ys) - min(ys)))


def link_flights(frames: list[FrameDets]) -> list[Flight]:
    """Chain detections frame to frame: each box joins the nearest open flight it could
    have travelled to; otherwise it starts a new one."""
    flights: list[Flight] = []
    for fd in frames:
        taken: set[int] = set()
        # closest pairs first so two balls in the air don't swap flights
        pairs = []
        for bi, (x, y, w, _c) in enumerate(fd.boxes):
            for fi, fl in enumerate(flights):
                lt, lx, ly, _ = fl.points[-1]
                dt = fd.t - lt
                if 0 < dt <= MAX_GAP:
                    d = float(np.hypot(x - lx, y - ly))
                    if d <= LINK_DIST + LINK_SPEED * dt:
                        pairs.append((d, bi, fi))
        used_b: set[int] = set()
        for d, bi, fi in sorted(pairs):
            if bi in used_b or fi in taken:
                continue
            x, y, w, _c = fd.boxes[bi]
            flights[fi].points.append((fd.t, x, y, w))
            used_b.add(bi)
            taken.add(fi)
        for bi, (x, y, w, _c) in enumerate(fd.boxes):
            if bi not in used_b:
                flights.append(Flight([(fd.t, x, y, w)]))
    return flights


def _exit_edge(f: Flight) -> str | None:
    """Which side edge (left/right/top) a flight ran out through, if any. Never the bottom:
    a shot doesn't leave that way."""
    if len(f.points) < 2:
        return None
    (_, x0, y0, _), (_, x1, y1, _) = f.points[-min(4, len(f.points))], f.points[-1]
    if y1 < EDGE and y1 < y0:
        return "top"
    if x1 < EDGE and x1 < x0:
        return "left"
    if x1 > 1 - EDGE and x1 > x0:
        return "right"
    return None


def _predict(f: Flight, t: float) -> tuple[float, float]:
    """Where the ball would be at t, carrying on along the end of the flight. Quadratic in
    both axes when there are enough points: gravity bends y, a panning phone bends x."""
    pts = f.points[-8:]
    ts = np.array([p[0] for p in pts])
    deg = 2 if len(pts) >= 6 else 1
    cx = np.polyfit(ts, [p[1] for p in pts], deg)
    cy = np.polyfit(ts, [p[2] for p in pts], deg)
    return float(np.polyval(cx, t)), float(np.polyval(cy, t))


def join_off_screen(flights: list[Flight]) -> list[Flight]:
    """A ball can leave the frame through the top or a side and come back into it (a high
    shot, or a phone panning to follow it). Join a flight that ran out of the frame with
    the one that comes back in where its path says it should."""
    flights = sorted(flights, key=lambda f: f.start_t)
    used: set[int] = set()
    out: list[Flight] = []
    for i, a in enumerate(flights):
        if i in used:
            continue
        cur = a
        while True:
            edge = _exit_edge(cur)
            nxt, best = None, None
            if edge is not None:
                _, ax, ay, _ = cur.points[-1]
                for j, b in enumerate(flights):
                    if j in used or j == i:
                        continue
                    gap = b.start_t - cur.end_t
                    if not 0 < gap <= OFF_SCREEN_MAX:
                        continue
                    _, bx, by, _ = b.points[0]
                    if edge == "top":       # the over-the-top rule that already works on real clips
                        ok = by < EDGE + 0.1 and abs(bx - ax) <= OVER_TOP_DX
                        miss = abs(bx - ax)
                    else:
                        px, py = _predict(cur, b.start_t)
                        miss = float(np.hypot(bx - px, by - py))
                        ok = miss <= JOIN_TOL
                    if ok and (best is None or miss < best):
                        nxt, best = j, miss
            if nxt is None:
                break
            used.add(nxt)
            cur = Flight(cur.points + flights[nxt].points)
        out.append(cur)
    return out


join_over_top = join_off_screen


def is_shot(f: Flight) -> bool:
    return len(f.points) >= MIN_POINTS and f.travel > MIN_TRAVEL and f.top < MAX_TOP


def pick_shots(flights: list[Flight], max_shots: int = MAX_SHOTS) -> list[Flight]:
    shots = [f for f in join_off_screen(flights) if is_shot(f)]
    shots = sorted(shots, key=lambda f: f.top)[:max_shots]     # tallest arcs win
    return sorted(shots, key=lambda f: f.start_t)
