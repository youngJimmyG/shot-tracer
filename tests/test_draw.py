import numpy as np

from shottracer.draw import draw_frame
from shottracer.path import PathPoint, ShotPath, Style

SIZE = (360, 640)


def _path(style="broadcast"):
    pts = [PathPoint(round(0.5 + i / 30, 6), 0.2 + 0.6 * i / 45, 0.75 - 0.5 * np.sin(np.pi * i / 45), "detected")
           for i in range(46)]
    return ShotPath(start_t=0.5, end_t=2.0, points=pts, style=Style(name=style))


def _alpha_near(img, x, y, r=6):
    w, h = SIZE
    cx, cy = int(x * w), int(y * h)
    return int(img[max(0, cy - r):cy + r, max(0, cx - r):cx + r, 3].max())


def test_output_shape_and_type():
    img = draw_frame(_path(), 1.0, SIZE)
    assert img.shape == (640, 360, 4) and img.dtype == np.uint8


def test_nothing_before_start():
    assert draw_frame(_path(), 0.3, SIZE)[..., 3].max() == 0


def test_line_reaches_the_ball_at_t_and_not_beyond():
    p = _path()
    img = draw_frame(p, 1.0, SIZE)
    at = min(p.points, key=lambda q: abs(q.t - 1.0))
    later = min(p.points, key=lambda q: abs(q.t - 1.8))
    assert _alpha_near(img, at.x, at.y) > 128
    assert _alpha_near(img, later.x, later.y) == 0


def test_whole_path_after_end():
    p = _path()
    img = draw_frame(p, 3.0, SIZE)
    assert _alpha_near(img, p.points[-1].x, p.points[-1].y) > 128
    assert _alpha_near(img, p.points[len(p.points) // 2].x, p.points[len(p.points) // 2].y) > 0


def test_glow_covers_more_pixels_than_broadcast():
    a = (draw_frame(_path("broadcast"), 1.5, SIZE)[..., 3] > 8).sum()
    b = (draw_frame(_path("glow"), 1.5, SIZE)[..., 3] > 8).sum()
    assert b > a * 1.3


def test_premultiplied_alpha():
    img = draw_frame(_path(), 1.5, SIZE).astype(int)
    assert (img[..., :3] <= img[..., 3:4]).all()


def test_empty_path_draws_nothing():
    p = ShotPath(start_t=0, end_t=0, points=[])
    assert draw_frame(p, 1.0, SIZE)[..., 3].max() == 0


def test_full_opacity_until_hold_ends():
    from shottracer.draw import tracer_opacity
    p = _path()   # ends 2.0, default hold 1.0 / fade 1.0
    assert tracer_opacity(p, 1.5) == 1.0 and tracer_opacity(p, 2.99) == 1.0


def test_half_way_through_fade_is_half():
    from shottracer.draw import tracer_opacity
    assert abs(tracer_opacity(_path(), 3.5) - 0.5) < 0.02
    full = draw_frame(_path(), 2.5, SIZE)[..., 3].astype(int).max()
    half = draw_frame(_path(), 3.5, SIZE)[..., 3].astype(int).max()
    assert abs(half - full / 2) <= 8


def test_gone_after_fade():
    assert draw_frame(_path(), 4.01, SIZE)[..., 3].max() == 0


def test_hold_and_fade_come_from_the_style():
    from shottracer.draw import tracer_opacity
    p = _path()
    p.style.hold, p.style.fade = 0.0, 0.5
    assert tracer_opacity(p, 2.25) == 0.5 and tracer_opacity(p, 2.6) == 0.0


def _shot(t0, t1, x0):
    pts = [PathPoint(round(t0 + i / 30, 6), x0 + 0.004 * i, 0.3 + 0.002 * i, "detected")
           for i in range(int((t1 - t0) * 30) + 1)]
    return ShotPath(start_t=pts[0].t, end_t=pts[-1].t, points=pts)


def test_overlapping_tracers_both_drawn():
    from shottracer.draw import draw_shots
    from shottracer.path import ClipShots, ShotEntry
    a, b = _shot(0.5, 1.0, 0.1), _shot(1.5, 2.0, 0.6)
    img = draw_shots(ClipShots([ShotEntry(a), ShotEntry(b)], Style()), 1.8, SIZE)
    assert _alpha_near(img, a.points[5].x, a.points[5].y) > 64      # A still holding
    assert _alpha_near(img, b.points[3].x, b.points[3].y) > 64      # B growing


def test_disabled_shot_not_drawn():
    from shottracer.draw import draw_shots
    from shottracer.path import ClipShots, ShotEntry
    a = _shot(0.5, 1.0, 0.1)
    assert draw_shots(ClipShots([ShotEntry(a, enabled=False)], Style()), 1.0, SIZE)[..., 3].max() == 0


def test_shots_use_the_clip_style():
    from shottracer.draw import draw_shots, tracer_opacity
    from shottracer.path import ClipShots, ShotEntry
    a = _shot(0.5, 1.0, 0.1)
    c = ClipShots([ShotEntry(a)], Style(hold=0.0, fade=0.2))
    assert draw_shots(c, 1.3, SIZE)[..., 3].max() == 0
