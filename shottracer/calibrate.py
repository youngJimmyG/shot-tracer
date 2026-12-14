"""Work out where the camera is from the painted court lines.

The court's layout is known (NBA, college, high school), and so is one point in the air: the
rim, where the tracer ends. Try camera positions that put the rim where it was seen, and keep
the one whose court lines land on the lines painted on the floor. Then fine-tune it.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from .court import COURTS, RIM, Camera

MAX_ERR = 0.012        # × image width: typical distance of a court line from a painted one
MIN_MATCHED = 3        # court lines that must each be found on the floor
TRUNC = 0.025          # × width: beyond this, a court point simply didn't find a painted line
INLIER = 0.008         # × width: a court point this close to a painted line counts as found
MIN_VISIBLE = 40       # court points that must be in view
COURT_MARGIN = 0.9     # another court must fit at least this much better to beat NBA


def floor_region(img_bgr: np.ndarray) -> np.ndarray:
    """The wood floor, as a 0/255 mask (wood-colored areas, gaps such as painted lines closed)."""
    H, W = img_bgr.shape[:2]
    h, s, v = cv2.split(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV))
    wood = ((h >= 5) & (h <= 30) & (s >= 35) & (v >= 110)).astype(np.uint8) * 255
    k = int(0.05 * W) | 1
    floor = cv2.morphologyEx(wood, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(floor)
    big = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 0.02 * W * H]
    return (np.isin(lab, big) * 255).astype(np.uint8)


def line_mask(img_bgr: np.ndarray) -> np.ndarray:
    """Painted court markings on the floor: thin, strongly dark or light, and long."""
    H, W = img_bgr.shape[:2]
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    k = int(max(9, 0.03 * W)) | 1
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    dark = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, ker) > 45
    light = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, ker) > 70
    m = ((dark | light) & (floor_region(img_bgr) > 0)).astype(np.uint8) * 255
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        span = max(w, h)
        if span > 0.06 * W and area < 0.5 * w * h + span * k * 0.6:   # long and thin, not a blob
            keep.append(i)
    return (np.isin(lab, keep) * 255).astype(np.uint8)


def floor_lines(img_bgr: np.ndarray) -> np.ndarray:
    """Straight stretches of painted line, (N, 4) pixels x0 y0 x1 y1."""
    m = line_mask(img_bgr)
    W = img_bgr.shape[1]
    segs = cv2.HoughLinesP(m, 1, np.pi / 360, threshold=int(0.06 * W),
                           minLineLength=int(0.08 * W), maxLineGap=int(0.01 * W))
    return np.zeros((0, 4)) if segs is None else segs.reshape(-1, 4).astype(float)


@dataclass
class Calibration:
    camera: Camera
    court: str
    error_px: float
    matched: int


def _level(yaw: float, pitch: float) -> np.ndarray:
    """Rotation of a camera held level (no tilt about its own axis): yaw from +y toward +x,
    pitch up from the horizon. Rows: right, down, forward."""
    fwd = np.array([np.cos(pitch) * np.sin(yaw), np.cos(pitch) * np.cos(yaw), np.sin(pitch)])
    right = np.array([np.cos(yaw), -np.sin(yaw), 0.0])
    return np.stack([right, np.cross(fwd, right), fwd])


def _aim(eye, f, roll, rim_px, size) -> Camera:
    """The camera at eye with focal f, tilted by roll, that sees the rim at rim_px."""
    W, H = size
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    eye = np.asarray(eye, float)
    dc = np.linalg.inv(K) @ np.array([rim_px[0], rim_px[1], 1.0])
    Rr = Rotation.from_rotvec([0, 0, roll]).as_matrix()
    a, b, c = Rr.T @ (dc / np.linalg.norm(dc))
    dw = np.asarray(RIM, float) - eye
    dw /= np.linalg.norm(dw)
    r = np.hypot(b, c)
    pitch = np.arctan2(b, c) + np.arcsin(np.clip(dw[2] / r, -1, 1))   # -b cos p + c sin p = dw_z
    w0 = _level(0.0, pitch).T @ np.array([a, b, c])
    yaw = np.arctan2(dw[0], dw[1]) - np.arctan2(w0[0], w0[1])
    R = Rr @ _level(yaw, pitch)
    return Camera(K, R, -R @ eye)


class _Scorer:
    """How well a camera's view of the court fits the frame, 0 (perfect) and up. Three parts:
    court lines should land on painted lines, painted lines should be court lines, and court
    lines should land on the floor."""
    Q = 4          # the painted-lines-are-court-lines check runs at quarter size

    def __init__(self, mask: np.ndarray, floor: np.ndarray | None = None):
        self.H, self.W = mask.shape
        self.dt = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 5).astype(np.float32)
        self.floor = (floor > 0) if floor is not None else np.ones_like(mask, bool)
        self.trunc = TRUNC * self.W
        ys, xs = np.nonzero(mask[::self.Q, ::self.Q])
        rng = np.random.default_rng(0)
        pick = rng.permutation(len(xs))[:1500]
        self.img_pts = np.stack([ys[pick], xs[pick]]) if len(xs) else None
        self.qsize = (mask.shape[1] // self.Q + 1, mask.shape[0] // self.Q + 1)

    def visible(self, cam: Camera, P: np.ndarray):
        dep = cam.depth(P)
        ok = dep > 1.0
        px = np.full((len(P), 2), -1.0)
        px[ok] = cam.project(P[ok])
        ok &= (px[:, 0] >= 0) & (px[:, 0] < self.W - 1) & (px[:, 1] >= 0) & (px[:, 1] < self.H - 1)
        return px, ok

    def dists(self, cam: Camera, P: np.ndarray):
        px, ok = self.visible(cam, P)
        d = np.full(len(P), np.nan)
        if ok.any():
            d[ok] = map_coordinates(self.dt, [px[ok, 1], px[ok, 0]], order=1)
        return d

    def _explained(self, cam: Camera, lines: list[np.ndarray]) -> float:
        """Share of painted-line pixels far from every court line (truncated, 0..1)."""
        if self.img_pts is None:
            return 1.0
        canvas = np.full((self.qsize[1], self.qsize[0]), 255, np.uint8)
        for ln in lines:
            P = ln[cam.depth(ln) > 1.0]
            if len(P) < 2:
                continue
            px = cam.project(P) / self.Q
            px = np.clip(px, -1e4, 1e4)
            cv2.polylines(canvas, [np.round(px * 4).astype(np.int32)], False, 0, 1, shift=2)
        dtq = cv2.distanceTransform(canvas, cv2.DIST_L2, 3)
        v = dtq[self.img_pts[0], self.img_pts[1]] * self.Q
        return float(np.mean(np.minimum(v, self.trunc)) / self.trunc)

    def cost(self, cam: Camera, P: np.ndarray, lines: list[np.ndarray] | None = None) -> float:
        px, ok = self.visible(cam, P)
        if ok.sum() < MIN_VISIBLE:
            return 2.0 + (MIN_VISIBLE - ok.sum()) / MIN_VISIBLE
        d = map_coordinates(self.dt, [px[ok, 1], px[ok, 0]], order=1)
        on = float(np.mean(np.minimum(d, self.trunc)) / self.trunc)
        off_floor = float(np.mean(~self.floor[px[ok, 1].astype(int), px[ok, 0].astype(int)]))
        c = on + off_floor
        if lines is not None:
            c += self._explained(cam, lines)
        return c


def _points(court: str) -> tuple[np.ndarray, list[slice]]:
    lines = COURTS[court].lines
    P = np.vstack(lines)
    idx, k = [], 0
    for ln in lines:
        idx.append(slice(k, k + len(ln)))
        k += len(ln)
    return P, idx


def _matched(sc: _Scorer, cam: Camera, P, idx) -> tuple[int, float]:
    d = sc.dists(cam, P)
    tol = INLIER * sc.W
    n, near = 0, []
    for sl in idx:
        v = d[sl]
        v = v[~np.isnan(v)]
        if len(v) >= 8 and np.mean(v <= tol) >= 0.6:
            n += 1
            near.append(v[v <= sc.trunc])
    err = float(np.median(np.concatenate(near))) if near else float("inf")
    return n, err


def _refine(sc: _Scorer, cam: Camera, P, lines, rim_px) -> Camera:
    rv0 = Rotation.from_matrix(cam.R).as_rotvec()
    x0 = np.concatenate([cam.center, rv0, [np.log(cam.K[0, 0])]])
    K = cam.K.copy()
    w_rim = 0.5

    def make(x):
        Kx = K.copy()
        Kx[0, 0] = Kx[1, 1] = np.exp(x[6])
        R = Rotation.from_rotvec(x[3:6]).as_matrix()
        return Camera(Kx, R, -R @ x[:3])

    def f(x):
        if x[2] < 0.5:
            return 10.0
        c = make(x)
        rp = c.project(np.array([RIM]))[0]
        return sc.cost(c, P, lines) + w_rim * float(np.sum((rp - rim_px) ** 2)) / sc.trunc ** 2

    r = minimize(f, x0, method="Powell", options={"maxiter": 4000, "xtol": 1e-3, "ftol": 1e-5})
    return make(r.x)


def calibrate(frames: list[np.ndarray], rim_px: tuple[float, float],
              focal_px: float | None) -> Calibration | None:
    """The camera that took these frames, or None if the court can't be made out."""
    if not frames:
        return None
    bg = np.median(np.stack(frames), axis=0).astype(np.uint8) if len(frames) > 1 else frames[0]
    mask = line_mask(bg)
    sc = _Scorer(mask, floor_region(bg))
    H, W = mask.shape
    size = (W, H)
    if np.count_nonzero(mask) < 0.002 * W * H:
        return None
    long_edge = max(W, H)
    fs = [focal_px] if focal_px else [k * long_edge for k in (0.45, 0.6, 0.75, 0.9, 1.1, 1.35)]

    # coarse search for each court layout, then fine-tune the best few
    aims = [_aim((x, y, h), f, 0.0, rim_px, size)
            for f in fs for h in (3.5, 5.0, 6.5)
            for x in np.arange(-30, 31, 3.0) for y in np.arange(2, 61, 3.0)
            if np.hypot(x - RIM[0], y - RIM[1]) >= 6]
    best: dict[str, tuple[float, Camera]] = {}
    for name in COURTS:
        Pc, _ = _points(name)
        lines = COURTS[name].lines
        sub = Pc[::3]
        pre = sorted(((sc.cost(cam, sub), k) for k, cam in enumerate(aims)))[:60]
        hyps = sorted(((sc.cost(aims[k], sub, lines), k) for _c, k in pre))[:5]
        for _c, k in hyps:
            ref = _refine(sc, aims[k], Pc, lines, np.asarray(rim_px, float))
            if focal_px and abs(ref.K[0, 0] / focal_px - 1) > 0.15:
                continue
            c = sc.cost(ref, Pc, lines)
            if name not in best or c < best[name][0]:
                best[name] = (c, ref)
    if not best:
        return None
    name = min(best, key=lambda k: best[k][0])
    if name != "nba" and "nba" in best and best[name][0] >= COURT_MARGIN * best["nba"][0]:
        name = "nba"                     # not clearly another court: use NBA
    cam = best[name][1]
    Pc, idx = _points(name)
    matched, err = _matched(sc, cam, Pc, idx)
    if matched < MIN_MATCHED or err > MAX_ERR * W:
        return None
    return Calibration(cam, name, err, matched)
