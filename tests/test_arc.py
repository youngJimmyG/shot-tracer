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


def test_jittery_detections_come_out_smooth():
    p = fit_path(_obs(noise=0.004), fps=FPS)
    assert max_second_difference(p.points) < 0.002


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
