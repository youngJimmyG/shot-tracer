"""Find ball-like candidates in a frame."""
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np


@dataclass
class Candidate:
    x: float      # proxy-frame pixels
    y: float
    r: float
    score: float


class Detector(Protocol):
    def detect(self, frame: np.ndarray, prev: np.ndarray | None,
               roi: tuple[int, int, int, int] | None) -> list[Candidate]: ...


class BlobDetector:
    """Basketball-orange blobs, favoring round ones and ones that moved since `prev`."""

    def __init__(self, h_lo=3, h_hi=25, s_min=80, v_min=50, min_area=6, min_circ=0.55):
        self.lo = np.array([h_lo, s_min, v_min], np.uint8)
        self.hi = np.array([h_hi, 255, 255], np.uint8)
        self.min_area = min_area
        self.min_circ = min_circ

    def detect(self, frame, prev, roi):
        H, W = frame.shape[:2]
        x0, y0, x1, y1 = 0, 0, W, H
        if roi is not None:
            rx, ry, rw, rh = roi
            x0, y0 = max(0, int(rx)), max(0, int(ry))
            x1, y1 = min(W, int(rx + rw)), min(H, int(ry + rh))
            if x1 <= x0 or y1 <= y0:
                return []
        crop = frame[y0:y1, x0:x1]
        mask = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), self.lo, self.hi)
        motion = None
        if prev is not None:
            diff = cv2.absdiff(crop, prev[y0:y1, x0:x1]).max(axis=2)
            motion = diff > 25
        n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out = []
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < self.min_area:
                continue
            bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            r = (bw + bh) / 4.0
            aspect = min(bw, bh) / max(bw, bh)
            fill = area / (np.pi * r * r) if r > 0 else 0
            circ = aspect * min(1.0, fill)
            if area >= 40 and circ < self.min_circ:
                continue
            if aspect < 0.4:
                continue
            score = circ
            if motion is not None:
                score *= 1.0 + 2.0 * float(motion[labels == i].mean())
            cx, cy = cents[i]
            out.append(Candidate(cx + x0, cy + y0, r, score))
        return out


def sample_color(frame: np.ndarray, x: float, y: float, r: float) -> np.ndarray:
    """Median Lab color of the middle of a ball at (x, y) with radius r (proxy pixels)."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    k = max(1, int(r * 0.6))
    patch = lab[max(0, int(y) - k):int(y) + k + 1, max(0, int(x) - k):int(x) + k + 1]
    return np.median(patch.reshape(-1, 3), axis=0).astype(np.float32)


class ColorDetector:
    """Blobs close to one learned ball color (Lab distance). Separates the ball from
    things of the same hue but different shade, like a wood ceiling or skin."""

    def __init__(self, ref_lab: np.ndarray, tol: float = 24.0, min_area: int = 4,
                 require_motion: bool = False, join: int = 9):
        self.join = join   # px: close gaps this wide (seams, blur) so a ball is one blob
        self.ref = np.asarray(ref_lab, np.float32)
        self.tol = tol
        self.min_area = min_area
        self.require_motion = require_motion

    def update(self, lab: np.ndarray, rate: float = 0.15) -> None:
        """Drift the reference toward the ball's current color (lighting changes in flight)."""
        self.ref = (1 - rate) * self.ref + rate * np.asarray(lab, np.float32)

    def detect(self, frame, prev, roi):
        H, W = frame.shape[:2]
        x0, y0, x1, y1 = 0, 0, W, H
        if roi is not None:
            rx, ry, rw, rh = roi
            x0, y0 = max(0, int(rx)), max(0, int(ry))
            x1, y1 = min(W, int(rx + rw)), min(H, int(ry + rh))
            if x1 <= x0 or y1 <= y0:
                return []
        crop = frame[y0:y1, x0:x1]
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
        dist = np.sqrt(((lab - self.ref) ** 2).sum(axis=2))
        mask = (dist < self.tol).astype(np.uint8)
        if self.join > 1:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.join, self.join))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        motion = None
        if prev is not None:
            motion = cv2.absdiff(crop, prev[y0:y1, x0:x1]).max(axis=2) > 25
        n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out = []
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < self.min_area:
                continue
            bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            aspect = min(bw, bh) / max(bw, bh)
            if aspect < 0.45:
                continue
            r = (bw + bh) / 4.0
            fill = min(1.0, area / (np.pi * r * r))
            score = aspect * fill
            if motion is not None:
                moved = float(motion[labels == i].mean())
                if self.require_motion and moved < 0.15:
                    continue
                score *= 1.0 + 2.0 * moved
            cx, cy = cents[i]
            out.append(Candidate(cx + x0, cy + y0, r, score))
        return out


def sample_tap_color(frame: np.ndarray, x: float, y: float, r: float) -> np.ndarray:
    """Ball color near a tap: the most colorful third of the pixels within r. A tap often
    lands on a seam or highlight; the ball's leather is the most colorful thing there."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    k = max(2, int(r))
    patch = lab[max(0, int(y) - k):int(y) + k + 1, max(0, int(x) - k):int(x) + k + 1].reshape(-1, 3)
    chroma = np.hypot(patch[:, 1] - 128, patch[:, 2] - 128)
    top = patch[chroma >= np.percentile(chroma, 67)]
    return np.median(top, axis=0).astype(np.float32)


def sample_matching_color(frame: np.ndarray, x: float, y: float, r: float,
                          ref: np.ndarray, tol: float) -> np.ndarray:
    """Median color of the pixels around (x, y) that already match the ball's color,
    so the learned color can follow lighting changes without drifting onto skin or wood."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    k = max(1, int(r))
    patch = lab[max(0, int(y) - k):int(y) + k + 1, max(0, int(x) - k):int(x) + k + 1].reshape(-1, 3)
    good = patch[np.sqrt(((patch - ref) ** 2).sum(axis=1)) < tol]
    return np.median(good, axis=0).astype(np.float32) if len(good) >= 4 else np.asarray(ref, np.float32)
