"""Test-only utilities."""
import json
import subprocess

import cv2
import numpy as np


def orange_center(img_bgr: np.ndarray):
    """Normalized center of the largest orange blob, or None."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (5, 120, 120), (25, 255, 255))
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    h, w = mask.shape
    return xs.mean() / w, ys.mean() / h


def max_error(points, truth: dict) -> float:
    """Largest distance between each point (with .t .x .y) and the truth parabola,
    over points inside the ball's visible time range."""
    from make_synthetic import truth_xy, BALL_T0, BALL_T1
    errs = []
    for p in points:
        if BALL_T0 <= p.t <= BALL_T1:
            tx, ty = truth_xy(p.t)
            errs.append(((p.x - tx) ** 2 + (p.y - ty) ** 2) ** 0.5)
    assert errs, "no points in the ball's time range"
    return max(errs)


def codec_tag(path: str) -> str:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                          "-show_entries", "stream=codec_tag_string", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)["streams"][0]["codec_tag_string"]


def frame_at(path: str, t: float) -> np.ndarray:
    """Decode one upright 8-bit BGR frame at time t (HDR tone-mapped)."""
    from shottracer.probe import probe
    from shottracer.proxy import iter_proxy
    info = probe(path)
    best = None
    for f in iter_proxy(info, long_edge=max(info.width, info.height), t0=max(0, t - 0.2), t1=t + 0.2):
        if best is None or abs(f.t - t) < abs(best.t - t):
            best = f
    return best.image


def sample_path_for(clip):
    """A ShotPath that follows the synthetic clip's ball exactly."""
    from make_synthetic import truth_xy, BALL_T0, BALL_T1
    from shottracer.path import PathPoint, ShotPath
    ts = [t for t in clip.truth["all_times"] if BALL_T0 <= t <= BALL_T1]
    pts = [PathPoint(t, *truth_xy(t), "detected") for t in ts]
    return ShotPath(start_t=pts[0].t, end_t=pts[-1].t, points=pts)


def one_shot(path):
    """Wrap a single ShotPath as a ClipShots (export's input)."""
    from shottracer.path import ClipShots, ShotEntry
    return ClipShots(shots=[ShotEntry(path)], style=path.style)


def orange_box(img_bgr: np.ndarray):
    """The orange ball's center and width in px (like a detector box), or None."""
    import cv2
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (8, 150, 150), (22, 255, 255))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[i, cv2.CC_STAT_AREA] < 6:
        return None
    return float(cen[i][0]), float(cen[i][1]), float(st[i, cv2.CC_STAT_WIDTH])


def stick_ankles(img_bgr: np.ndarray):
    """A pose-model stand-in for the synthetic court clips: the bottom ends of the
    stick figure's two legs, as one person's 17 COCO keypoints."""
    import cv2
    leg = np.all(np.abs(img_bgr.astype(int) - (90, 60, 40)) < 14, axis=2).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(leg)
    if n < 2:
        return []
    body = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))    # the figure, not edges of painted lines
    ys, xs = np.nonzero(lab == body)
    if len(xs) < 20:
        return []
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    mid = np.median(xs)
    for j, side in ((15, xs < mid), (16, xs >= mid)):
        if side.sum() == 0:
            return []
        y = ys[side].max()
        x = xs[side][ys[side] >= y - 2].mean()
        k[j] = (x, y - 3, 0.9)                   # the line's round end sits ~half its width below the ankle
    k[:15, 0], k[:15, 1] = mid, ys.min()
    return [k]
