"""Find the shooter's feet around the release with a body-pose model, for jump and distance."""
import os
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .probe import ClipInfo
from .proxy import iter_proxy

PoseModel = Callable[[np.ndarray], list[np.ndarray]]   # image → per person (17, 3): x px, y px, conf
L_ANKLE, R_ANKLE = 15, 16                              # COCO keypoints
MIN_CONF = 0.3
SIDE = 0.25            # shooter's feet within this share of the width of the ball at release
FOLLOW = 0.12          # frame to frame, the same person's feet move less than this
POSE_EDGE = 960


@dataclass
class AnkleTrack:
    times: list[float]
    left: list[tuple[float, float] | None]       # normalized display coords
    right: list[tuple[float, float] | None]
    release_t: float

    @property
    def mid(self) -> list[tuple[float, float] | None]:
        out = []
        for a, b in zip(self.left, self.right):
            pts = [p for p in (a, b) if p is not None]
            out.append(None if not pts else (float(np.mean([p[0] for p in pts])),
                                             float(np.mean([p[1] for p in pts]))))
        return out


def yolo_pose_model(weights: str | None = None) -> PoseModel:
    """Ultralytics YOLO pose (official COCO weights)."""
    from ultralytics import YOLO
    from .ball_model import pick_device
    m = YOLO(weights or os.environ.get("SHOTTRACER_POSE_MODEL", "yolo11s-pose.pt"))
    device = pick_device()

    def run(img: np.ndarray):
        r = m.predict(img, imgsz=POSE_EDGE, conf=0.25, device=device, verbose=False)[0]
        if r.keypoints is None:
            return []
        return [np.asarray(k) for k in r.keypoints.data.cpu().numpy()]
    return run


def _ankles(k: np.ndarray, size):
    W, H = size
    pts = []
    for j in (L_ANKLE, R_ANKLE):
        x, y, c = k[j]
        pts.append((x / W, y / H) if c >= MIN_CONF else None)
    return pts


def _mid(pair):
    pts = [p for p in pair if p is not None]
    return None if not pts else (np.mean([p[0] for p in pts]), np.mean([p[1] for p in pts]))


def pick_ankles(samples: list[tuple[float, list[np.ndarray]]], release_t: float,
                release_xy: tuple[float, float], size: tuple[int, int]) -> AnkleTrack | None:
    """From per-frame people, follow the shooter: at the release, the person whose feet are
    under the ball; then the nearest person frame to frame, forwards and backwards."""
    samples = sorted(samples or [], key=lambda s: s[0])
    if not samples:
        return None
    people = [[_ankles(k, size) for k in ks] for _t, ks in samples]
    # seed: the frame nearest the release that has someone under the ball
    order = sorted(range(len(samples)), key=lambda i: abs(samples[i][0] - release_t))
    seed = None
    for i in order[:8]:
        best = None
        for pair in people[i]:
            m = _mid(pair)
            if m is None or m[1] <= release_xy[1] or abs(m[0] - release_xy[0]) > SIDE:
                continue
            d = abs(m[0] - release_xy[0])
            if best is None or d < best[0]:
                best = (d, pair)
        if best:
            seed = (i, best[1])
            break
    if seed is None:
        return None
    seed_i, seed_pair = seed
    chosen: list = [None] * len(samples)
    chosen[seed_i] = seed_pair
    for rng in (range(seed_i + 1, len(samples)), range(seed_i - 1, -1, -1)):
        prev = _mid(seed_pair)
        for i in rng:
            cands = [(np.hypot(*(np.subtract(_mid(p), prev))), p) for p in people[i] if _mid(p) is not None]
            cands = [c for c in cands if c[0] <= FOLLOW]
            if cands:
                p = min(cands, key=lambda c: c[0])[1]
                chosen[i] = p
                prev = _mid(p)
    return AnkleTrack([t for t, _ in samples],
                      [None if c is None else c[0] for c in chosen],
                      [None if c is None else c[1] for c in chosen], release_t)


TAKEOFF = (-0.55, -0.2)    # s from release: feet still on the floor just before the jump
AIR = (-0.2, 0.25)         # s from release: in the air
LANDING = (0.3, 0.55)      # s from release: back on the floor


def _window(track: AnkleTrack, w):
    return [m for t, m in zip(track.times, track.mid)
            if m is not None and w[0] <= t - track.release_t <= w[1]]


def takeoff_feet(track: AnkleTrack) -> tuple[float, float] | None:
    """Where the shooter's feet were on the floor just before the jump (normalized)."""
    pts = _window(track, TAKEOFF)
    if not pts:
        return None
    m = max(pts, key=lambda p: p[1])           # lowest in the frame = on the floor
    return float(m[0]), float(m[1])


def feet_at_release(track: AnkleTrack) -> tuple[float, float] | None:
    """Where the shooter's feet are as the ball leaves the hands (normalized)."""
    pts = [(abs(t - track.release_t), m) for t, m in zip(track.times, track.mid) if m is not None]
    pts = [p for p in pts if p[0] <= 0.2]
    if not pts:
        return None
    m = min(pts, key=lambda p: p[0])[1]
    return float(m[0]), float(m[1])


def ankle_rise(track: AnkleTrack) -> float | None:
    """How far up the ankles went, as a share of the frame height, against the floor just
    before takeoff and just after landing (so walking into the shot doesn't count)."""
    floor = [max(p[1] for p in w) for w in (_window(track, TAKEOFF), _window(track, LANDING)) if w]
    air = _window(track, AIR)
    if not floor or not air:
        return None
    return max(0.0, float(np.mean(floor) - min(p[1] for p in air)))


def find_shooter(info: ClipInfo, release_t: float, release_xy: tuple[float, float],
                 model: PoseModel, before: float = 1.0, after: float = 0.5) -> AnkleTrack | None:
    samples, size = [], None
    for f in iter_proxy(info, long_edge=POSE_EDGE, t0=max(0.0, release_t - before), t1=release_t + after):
        size = (f.image.shape[1], f.image.shape[0])
        samples.append((f.t, model(f.image)))
    return pick_ankles(samples, release_t, release_xy, size) if size else None
