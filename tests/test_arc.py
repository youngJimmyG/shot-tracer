import numpy as np

from helpers import max_error
from make_synthetic import truth_xy
from shottracer.arc import fit_path, trim
from shottracer.track import Observation

FPS = 30


def _obs(t0=0.5, t1=2.0, drop=None, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(int(round((t1 - t0) * FPS)) + 1):
        t = round(t0 + i / FPS, 6)
        if drop and drop[0] <= t <= drop[1]:
            continue
        x, y = truth_xy(t)
        out.append(Observation(t, x + rng.normal(0, noise), y + rng.normal(0, noise)))
    return out


def max_second_difference(points):
    xy = np.array([(p.x, p.y) for p in points])
    return float(np.abs(np.diff(xy, n=2, axis=0)).max())


def test_fills_gap_on_the_true_arc(gap_clip):
    p = fit_path(_obs(drop=(1.0, 1.4)), fps=FPS)
    assert max_error(p.points, gap_clip.truth) < 0.01
    assert {pt.source for pt in p.points if 1.05 < pt.t < 1.35} == {"fitted"}
    assert {pt.source for pt in p.points if pt.t < 0.95} == {"detected"}


def test_never_extends_past_last_sighting_plus_half_second():
    p = fit_path(_obs(t1=1.2), fps=FPS)
    assert p.end_t <= 1.7
    assert all(-0.1 <= pt.x <= 1.1 and -0.1 <= pt.y <= 1.1 for pt in p.points)


def test_path_is_cut_where_the_arc_leaves_the_frame():
    # ball heading off the bottom of the frame after the last sighting
    p = fit_path(_obs(t0=1.5, t1=2.0), fps=FPS)
    assert all(pt.y <= 1.1 for pt in p.points)


def jitter(points):
    """Second differences of the path minus those of the true arc: wobble, not curvature."""
    xy = np.array([(p.x, p.y) for p in points])
    tr = np.array([truth_xy(p.t) for p in points])
    return float(np.abs(np.diff(xy - tr, n=2, axis=0)).max())


def test_jittery_detections_come_out_smooth():
    for seed in range(5):
        p = fit_path(_obs(noise=0.004, seed=seed), fps=FPS)
        assert jitter([q for q in p.points if q.t <= 2.0]) < 0.0015


def test_one_wild_detection_is_ignored():
    obs = _obs()
    obs[20] = Observation(obs[20].t, 0.9, 0.1)
    p = fit_path(obs, fps=FPS)
    near = min(p.points, key=lambda q: abs(q.t - obs[20].t))
    assert abs(near.x - truth_xy(near.t)[0]) < 0.01


def test_points_are_evenly_spaced_at_fps():
    p = fit_path(_obs(), fps=FPS)
    dts = np.diff([q.t for q in p.points])
    assert np.allclose(dts, 1 / FPS, atol=1e-6)
    assert p.start_t == p.points[0].t


def test_too_few_observations_gives_empty_path():
    p = fit_path(_obs(t0=0.5, t1=0.55), fps=FPS)
    assert p.points == []


def test_trim_keeps_only_the_window():
    p = trim(fit_path(_obs(), fps=FPS), 0.8, 1.5)
    assert p.start_t >= 0.8 - 1e-9 and p.end_t <= 1.5 + 1e-9
    assert all(0.8 - 1e-9 <= q.t <= 1.5 + 1e-9 for q in p.points)


def test_a_bounce_at_the_end_does_not_bend_the_flight():
    obs = _obs(t1=1.8)
    x, y = truth_xy(1.8)
    for k in range(1, 13):          # ball drops straight down after hitting the rim
        obs.append(Observation(round(1.8 + k / FPS, 6), x, y + 0.03 * k))
    p = fit_path(obs, fps=FPS)
    flight = [q for q in p.points if q.t <= 1.75]
    assert max(abs(q.x - truth_xy(q.t)[0]) + abs(q.y - truth_xy(q.t)[1]) for q in flight) < 0.01


def test_gap_fill_uses_only_nearby_flight():
    # gap mid-flight, then a bounce much later: the gap must still sit on the true arc
    obs = [o for o in _obs(t1=1.8) if not (1.0 <= o.t <= 1.3)]
    x, y = truth_xy(1.8)
    for k in range(1, 13):
        obs.append(Observation(round(1.8 + k / FPS, 6), x - 0.02 * k, y))
    p = fit_path(obs, fps=FPS)
    gap = [q for q in p.points if 1.05 < q.t < 1.25]
    assert gap and max(abs(q.y - truth_xy(q.t)[1]) for q in gap) < 0.01


def test_fit_path_without_extension_ends_at_last_sighting():
    obs = _obs(t1=1.5)
    assert abs(fit_path(obs, fps=FPS, extend=0).end_t - obs[-1].t) < 1e-6


def test_last_points_are_never_dropped_as_outliers():
    # the ball stalls in the net at the very end: that point is the rim, keep it
    obs = _obs(t1=1.5)
    x, y = truth_xy(1.5)
    obs.append(Observation(round(1.5 + 2 / FPS, 6), x + 0.004, y + 0.02))
    p = fit_path(obs, fps=FPS, extend=0)
    assert abs(p.end_t - obs[-1].t) < 1e-6


def test_path_goes_over_the_top_of_the_frame_and_back():
    # the ball is out of view above the frame between 1.0 and 1.5 s: the path keeps its arc
    # there (y < 0, clipped when drawn) instead of jumping straight from exit to re-entry
    def xy(t):
        u = t - 0.5                        # peaks at y ≈ -0.28, above the frame
        return 0.6 - 0.1 * u, 0.5 - 2.5 * u + 2.0 * u * u
    obs = [Observation(round(0.5 + k / FPS, 6), *xy(0.5 + k / FPS)) for k in range(37)]
    obs = [o for o in obs if o.y >= 0.0]
    p = fit_path(obs, fps=FPS, extend=0)
    gap = [q for q in p.points if q.y < 0]
    assert gap, "no points above the frame"
    ys = np.array([q.y for q in p.points])
    assert min(ys) < -0.2                               # follows the arc up out of view
    assert np.allclose(np.diff([q.t for q in p.points]), 1 / FPS, atol=1e-6)   # no skipped stretch
