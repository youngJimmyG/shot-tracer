import numpy as np
import pytest

from make_synthetic import Shot3D, behind_shooter_camera, make_court_clip
from shottracer.calibrate import calibrate, floor_lines
from shottracer.court import RIM, ray_plane
from shottracer.probe import probe
from shottracer.proxy import iter_proxy


def _frames(path, t0, t1):
    info = probe(path)
    fr = [f.image for f in iter_proxy(info, long_edge=960, t0=t0, t1=t1)]
    return info, fr[::3]


def _floor_distance(cam, feet_px):
    o, d = cam.ray(np.array([feet_px]))
    p = ray_plane(o, d, np.zeros(3), np.array([0, 0, 1.0]))[0]
    return float(np.hypot(p[0] - RIM[0], p[1] - RIM[1]))


@pytest.fixture(scope="module")
def nba_clip(tmp_path_factory):
    p = str(tmp_path_factory.mktemp("court") / "nba.mov")
    shot = Shot3D(feet=(6.0, 27.0), release_t=1.0)
    cam = behind_shooter_camera()
    truth = make_court_clip(p, [shot], [(0.0, cam)], focal_tag=26)
    return p, truth


def _check(path, truth, court):
    info, frames = _frames(path, 0.5, 2.0)
    s, cam = truth.shots[0], truth.cameras[0][1]
    rim_px = cam.project(np.array([RIM]))[0]
    cal = calibrate(frames, tuple(rim_px), None)
    assert cal is not None and cal.court == court
    feet_px = cam.project(np.array([[*s.feet, 0.0]]))[0]
    assert abs(_floor_distance(cal.camera, feet_px) - s.dist) < 1.0
    return cal


def test_floor_lines_finds_the_painted_lines(nba_clip):
    path, truth = nba_clip
    _, frames = _frames(path, 0.0, 0.2)
    segs = floor_lines(frames[0])
    assert len(segs) >= 4


def test_recovers_camera_on_synthetic_court(nba_clip):
    path, truth = nba_clip
    cal = _check(path, truth, "nba")
    assert cal.matched >= 3


def test_picks_hs_court_when_drawn(tmp_path):
    p = str(tmp_path / "hs.mov")
    shot = Shot3D(feet=(5.0, 24.0), release_t=1.0)
    truth = make_court_clip(p, [shot], [(0.0, behind_shooter_camera(eye=(8.0, 37.0, 5.0)))], court="hs")
    _check(p, truth, "hs")


def test_no_lines_returns_none(tmp_path):
    p = str(tmp_path / "bare.mov")
    shot = Shot3D(feet=(6.0, 27.0), release_t=1.0)
    truth = make_court_clip(p, [shot], [(0.0, behind_shooter_camera())], lines=False)
    _, frames = _frames(p, 0.5, 2.0)
    rim_px = truth.cameras[0][1].project(np.array([RIM]))[0]
    assert calibrate(frames, tuple(rim_px), None) is None


def test_focal_hint_is_used_when_given(nba_clip):
    path, truth = nba_clip
    _, frames = _frames(path, 0.5, 2.0)
    cam = truth.cameras[0][1]
    rim_px = cam.project(np.array([RIM]))[0]
    cal = calibrate(frames, tuple(rim_px), focal_px=cam.K[0, 0] * 960 / 960)
    assert cal is not None and abs(cal.camera.K[0, 0] / cam.K[0, 0] - 1) < 0.1


def test_probe_reads_focal_when_tagged(nba_clip):
    assert probe(nba_clip[0]).focal_35mm == 26.0
