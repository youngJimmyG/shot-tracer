import cv2
import numpy as np

from make_synthetic import ORANGE_BGR
from shottracer.detect import BlobDetector


def _frame(balls=(), size=(360, 640)):
    w, h = size
    img = np.full((h, w, 3), (60, 50, 45), np.uint8)
    for x, y in balls:
        cv2.circle(img, (x, y), 10, ORANGE_BGR, -1, cv2.LINE_AA)
    return img


def test_finds_single_ball():
    c = BlobDetector().detect(_frame([(100, 200)]), None, None)
    assert len(c) == 1
    assert abs(c[0].x - 100) <= 3 and abs(c[0].y - 200) <= 3
    assert 7 <= c[0].r <= 13


def test_no_ball_no_candidates():
    assert BlobDetector().detect(_frame(), None, None) == []


def test_moving_ball_scores_higher_than_stationary():
    prev = _frame([(50, 50), (200, 300)])
    cur = _frame([(50, 50), (215, 290)])
    c = BlobDetector().detect(cur, prev, None)
    best = max(c, key=lambda k: k.score)
    assert abs(best.x - 215) <= 3 and abs(best.y - 290) <= 3


def test_roi_excludes_balls_outside():
    c = BlobDetector().detect(_frame([(50, 50), (200, 300)]), None, (150, 250, 100, 100))
    assert len(c) == 1 and abs(c[0].x - 200) <= 3


def test_tiny_ball_is_found():
    img = np.full((640, 360, 3), (60, 50, 45), np.uint8)
    cv2.circle(img, (120, 220), 4, ORANGE_BGR, -1, cv2.LINE_AA)
    c = BlobDetector().detect(img, None, None)
    assert len(c) == 1 and abs(c[0].x - 120) <= 2


def test_color_detector_separates_ball_from_similar_brown_background():
    from shottracer.detect import ColorDetector, sample_color
    img = _frame()
    cv2.rectangle(img, (0, 150), (360, 300), (40, 75, 130), -1)      # brown band
    cv2.circle(img, (180, 200), 10, ORANGE_BGR, -1, cv2.LINE_AA)       # ball on the band
    ref = sample_color(img, 180, 200, 10)
    c = ColorDetector(ref).detect(img, None, None)
    best = max(c, key=lambda k: k.score)
    assert abs(best.x - 180) <= 2 and abs(best.y - 200) <= 2 and 7 <= best.r <= 13


def test_color_detector_ignores_static_blobs_when_motion_known():
    from shottracer.detect import ColorDetector, sample_color
    prev = _frame([(50, 50), (200, 300)])
    cur = _frame([(50, 50), (215, 290)])
    c = ColorDetector(sample_color(cur, 50, 50, 10), require_motion=True).detect(cur, prev, None)
    assert len(c) == 1 and abs(c[0].x - 215) <= 3
