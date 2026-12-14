"""Basketball court layouts and the camera geometry that puts them into a video frame.

Court frame, in feet: origin at the middle of the baseline under the basket, +y runs out onto
the court, +x to the right as seen from the baseline looking out, z is up. The floor is z = 0.
"""
from dataclasses import dataclass

import numpy as np

RIM = (0.0, 5.25, 10.0)        # rim center: 63 in from the baseline, 10 ft up
RIM_RADIUS = 0.75              # 18 in across
HALF_WIDTH = 25.0
FT_LINE_Y = 19.0
STEP = 0.5                     # ft between sampled points along a line


def _segment(a, b) -> np.ndarray:
    a, b = np.array(a, float), np.array(b, float)
    n = max(2, int(np.ceil(np.linalg.norm(b - a) / STEP)) + 1)
    u = np.linspace(0, 1, n)[:, None]
    p = a + u * (b - a)
    return np.hstack([p, np.zeros((n, 1))])


def _arc(cx, cy, r, a0, a1) -> np.ndarray:
    n = max(2, int(np.ceil(abs(a1 - a0) * r / STEP)) + 1)
    a = np.linspace(a0, a1, n)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a), np.zeros(n)], axis=1)


@dataclass
class Court:
    name: str
    lane: list[np.ndarray]
    three: list[np.ndarray]
    other: list[np.ndarray]

    @property
    def lines(self) -> list[np.ndarray]:
        return self.lane + self.three + self.other


def _court(name: str, lane_w: float, r3: float, corner_x: float, half_len: float) -> Court:
    hw = lane_w / 2
    lane = [_segment((-hw, 0), (-hw, FT_LINE_Y)), _segment((hw, 0), (hw, FT_LINE_Y)),
            _segment((-hw, FT_LINE_Y), (hw, FT_LINE_Y))]
    cy = RIM[1]
    straight_to = cy + np.sqrt(max(0.0, r3 ** 2 - corner_x ** 2))
    a0 = np.arctan2(straight_to - cy, corner_x)
    three = [_segment((-corner_x, 0), (-corner_x, straight_to)),
             _segment((corner_x, 0), (corner_x, straight_to)),
             _arc(0, cy, r3, a0, np.pi - a0)]
    other = [_segment((-HALF_WIDTH, 0), (HALF_WIDTH, 0)),                         # baseline
             _segment((-HALF_WIDTH, 0), (-HALF_WIDTH, half_len)),                 # sidelines
             _segment((HALF_WIDTH, 0), (HALF_WIDTH, half_len)),
             _segment((-HALF_WIDTH, half_len), (HALF_WIDTH, half_len)),           # half-court line
             _arc(0, FT_LINE_Y, 6.0, 0, np.pi)]                                   # free-throw circle
    return Court(name, lane, three, other)


COURTS: dict[str, Court] = {
    "nba": _court("nba", 16.0, 23.75, 22.0, 47.0),
    "ncaa": _court("ncaa", 12.0, 22.146, 21.65, 47.0),
    "hs": _court("hs", 12.0, 19.75, 19.75, 42.0),
}


@dataclass
class Camera:
    """Pinhole camera: a court point X lands at pixel K (R X + t)."""
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray

    @classmethod
    def look_at(cls, eye, target, f_px: float, size: tuple[int, int], roll: float = 0.0) -> "Camera":
        eye, target = np.asarray(eye, float), np.asarray(target, float)
        z = target - eye
        z /= np.linalg.norm(z)
        x = np.cross(z, (0.0, 0.0, 1.0))
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.stack([x, y, z])
        if roll:
            c, s = np.cos(roll), np.sin(roll)
            R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R
        W, H = size
        K = np.array([[f_px, 0, W / 2], [0, f_px, H / 2], [0, 0, 1.0]])
        return cls(K, R, -R @ eye)

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.t

    def depth(self, P: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(P) @ self.R.T + self.t)[:, 2]

    def project(self, P: np.ndarray) -> np.ndarray:
        Xc = np.atleast_2d(P) @ self.R.T + self.t
        x = Xc @ self.K.T
        return x[:, :2] / x[:, 2:3]

    def ray(self, px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        px = np.atleast_2d(np.asarray(px, float))
        h = np.hstack([px, np.ones((len(px), 1))])
        d = h @ np.linalg.inv(self.K).T @ self.R          # = (R^T K^-1 h)^T
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return self.center, d


def ray_plane(origin: np.ndarray, dirs: np.ndarray, plane_point: np.ndarray,
              plane_normal: np.ndarray) -> np.ndarray:
    """Where each ray meets the plane."""
    n = np.asarray(plane_normal, float)
    s = ((np.asarray(plane_point, float) - origin) @ n) / (dirs @ n)
    return origin + s[:, None] * dirs


def shot_plane(feet_xy_ft, rim=RIM) -> tuple[np.ndarray, np.ndarray]:
    """The upright plane through the shooter's feet and the rim: a shot flies in it."""
    f = np.array([feet_xy_ft[0], feet_xy_ft[1], 0.0])
    d = np.array([rim[0] - f[0], rim[1] - f[1], 0.0])
    n = np.array([-d[1], d[0], 0.0])
    return f, n / np.linalg.norm(n)
