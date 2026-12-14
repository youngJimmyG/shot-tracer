import numpy as np

from shottracer.court import COURTS, RIM, Camera, ray_plane, shot_plane


def cam():
    return Camera.look_at(eye=(8.0, 30.0, 5.5), target=RIM, f_px=900.0, size=(1080, 1920))


def test_project_then_ray_hits_the_floor_point():
    c = cam()
    P = np.vstack([ln for ln in COURTS["nba"].lines])
    P = P[c.depth(P) > 0]
    px = c.project(P)
    o, d = c.ray(px)
    back = ray_plane(o, d, np.zeros(3), np.array([0.0, 0.0, 1.0]))
    assert np.abs(back - P).max() < 1e-6


def test_rim_projects_to_image_center_when_looked_at():
    px = cam().project(np.array([RIM]))[0]
    assert np.allclose(px, (540, 960), atol=1e-6)


def test_shot_plane_contains_feet_and_rim():
    p, n = shot_plane(np.array([10.0, 25.0]))
    for q in (np.array([10.0, 25.0, 0.0]), np.array([10.0, 25.0, 7.0]), np.array(RIM)):
        assert abs(np.dot(q - p, n)) < 1e-9
    assert abs(n[2]) < 1e-12                 # vertical


def _arc_points(name):
    pts = np.vstack(COURTS[name].three)
    return pts


def test_nba_three_point_arc_is_23_75_from_rim():
    pts = _arc_points("nba")
    arc = pts[pts[:, 1] > 14.3]
    d = np.hypot(arc[:, 0] - RIM[0], arc[:, 1] - RIM[1])
    assert np.allclose(d, 23.75, atol=0.01)
    corners = pts[pts[:, 1] < 14.0]
    assert np.allclose(np.abs(corners[:, 0]), 22.0)


def test_hs_corner_straight_ends_at_rim_depth():
    pts = _arc_points("hs")
    corners = pts[pts[:, 1] < 5.25 - 1e-6]
    assert np.allclose(np.abs(corners[:, 0]), 19.75)
    arc = pts[pts[:, 1] > 5.25 + 1e-6]
    assert np.allclose(np.hypot(arc[:, 0], arc[:, 1] - 5.25), 19.75, atol=0.01)


def test_lane_widths():
    for name, w in (("nba", 16), ("ncaa", 12), ("hs", 12)):
        xs = np.vstack(COURTS[name].lane)[:, 0]
        assert np.isclose(np.abs(xs).max(), w / 2)
