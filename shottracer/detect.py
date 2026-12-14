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
