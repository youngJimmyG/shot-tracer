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


def is_shot(f: Flight) -> bool:
    return len(f.points) >= MIN_POINTS and f.travel > MIN_TRAVEL and f.top < MAX_TOP


def pick_shots(flights: list[Flight], max_shots: int = MAX_SHOTS) -> list[Flight]:
    shots = [f for f in flights if is_shot(f)]
    shots = sorted(shots, key=lambda f: f.top)[:max_shots]     # tallest arcs win
    return sorted(shots, key=lambda f: f.start_t)
