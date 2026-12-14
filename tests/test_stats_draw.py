import numpy as np

from shottracer.path import ClipShots, PathPoint, ShotEntry, ShotPath, ShotStats, Style
from shottracer.stats_draw import BUCKET_RGB, MISS_RGB, draw_stats, stat_layout

SIZE = (540, 960)


def _path():
    pts = []
    for k in range(31):                    # release (0.6, 0.5) → apex → rim (0.4, 0.3), 1.0–2.0 s
        u = k / 30
        pts.append(PathPoint(1.0 + u, 0.6 - 0.2 * u, 0.5 - 0.7 * u + 0.5 * u * u, "fitted"))
    return ShotPath(1.0, 2.0, pts)


def _stats(**kw):
    d = dict(method="ball", release_t=1.0, apex_t=1.7, rim_t=2.0, feet=(0.75, 0.85), jump_in=12,
             distance_ft=24, angle_deg=52, speed_mph=21, peak_ft=16, result="bucket")
    d.update(kw)
    return ShotStats(**d)


def _alpha_in(img, box):
    x, y, w, h = (int(round(v)) for v in box)
    return int(img[max(0, y):y + h, max(0, x):x + w, 3].sum())


def _center_rgb(img, box):
    x, y, w, h = box
    cx, cy = int(x + h * 0.2), int(y + h / 2)          # inside the rounded end, before the text
    a = img[cy, cx, 3] / 255
    return img[cy, cx, :3] / max(a, 1e-6)


def test_layout_has_every_known_stat_and_times():
    lay = stat_layout(_path(), _stats(), Style(), SIZE)
    assert set(lay) == {"jump", "dist", "angle", "speed", "peak", "result"}
    assert lay["jump"].appear_t == lay["dist"].appear_t == lay["angle"].appear_t == 1.0
    assert lay["peak"].appear_t == 1.7 and lay["result"].appear_t == 2.0


def test_no_pills_before_release():
    img = draw_stats(_path(), _stats(), Style(), 0.95, SIZE)
    assert img[..., 3].max() == 0


def test_jump_and_distance_show_by_the_feet_at_release():
    lay = stat_layout(_path(), _stats(), Style(), SIZE)
    img = draw_stats(_path(), _stats(), Style(), 1.3, SIZE)
    for k in ("jump", "dist"):
        assert _alpha_in(img, lay[k].box) > 0
        x, y, w, h = lay[k].box
        assert abs((x + w / 2) / SIZE[0] - 0.75) < 0.25 and abs((y + h / 2) / SIZE[1] - 0.85) < 0.05
        assert not (x <= 0.75 * SIZE[0] <= x + w)            # beside the feet, not on them


def test_peak_appears_only_after_apex():
    lay = stat_layout(_path(), _stats(), Style(), SIZE)
    assert _alpha_in(draw_stats(_path(), _stats(), Style(), 1.6, SIZE), lay["peak"].box) == 0
    assert _alpha_in(draw_stats(_path(), _stats(), Style(), 1.9, SIZE), lay["peak"].box) > 0


def test_result_pill_green_for_bucket_grey_for_miss():
    for res, rgb in (("bucket", BUCKET_RGB), ("miss", MISS_RGB)):
        st = _stats(result=res)
        lay = stat_layout(_path(), st, Style(), SIZE)
        img = draw_stats(_path(), st, Style(), 2.5, SIZE)
        assert np.abs(_center_rgb(img, lay["result"].box) - np.array(rgb)).max() < 20


def test_missing_value_draws_no_pill():
    st = _stats(jump_in=None, result=None, feet=None, distance_ft=None)
    assert set(stat_layout(_path(), st, Style(), SIZE)) == {"angle", "speed", "peak"}


def test_pills_fade_with_tracer():
    style = Style(hold=1.0, fade=1.0)
    assert draw_stats(_path(), _stats(), style, 2.5, SIZE)[..., 3].max() > 200
    assert draw_stats(_path(), _stats(), style, 4.01, SIZE)[..., 3].max() == 0


def test_pills_stay_inside_the_frame():
    st = _stats(feet=(0.99, 0.99))
    p = _path()
    p.points = [PathPoint(q.t, q.x, q.y - 0.6, q.source) for q in p.points]    # apex above the frame
    for k, it in stat_layout(p, st, Style(), SIZE).items():
        x, y, w, h = it.box
        assert x >= 0 and y >= 0 and x + w <= SIZE[0] and y + h <= SIZE[1], k


def test_switch_off_draws_only_tracer():
    from shottracer.draw import draw_shots
    e = ShotEntry(_path(), True, _stats())
    on = draw_shots(ClipShots([e], Style(), show_stats=True), 2.5, SIZE)
    off = draw_shots(ClipShots([e], Style(), show_stats=False), 2.5, SIZE)
    bare = draw_shots(ClipShots([ShotEntry(_path())], Style()), 2.5, SIZE)
    assert np.array_equal(off, bare) and not np.array_equal(on, off)


def test_export_redraws_while_a_pill_fades_in():
    from shottracer.draw import stats_phase
    st = _stats()
    assert isinstance(stats_phase(st, 2.05), tuple)          # result pill fading in
    assert stats_phase(st, 2.5) == stats_phase(st, 2.6)       # settled
