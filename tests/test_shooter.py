import numpy as np

from shottracer.shooter import AnkleTrack, ankle_rise, pick_ankles, takeoff_feet

W, H = 540, 960


def person(ax, ay, conf=0.9):
    """17 COCO keypoints in px with both ankles at (ax ± 10, ay)."""
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    k[:, 0], k[:, 1] = ax, ay - 200
    k[15] = (ax - 10, ay, conf)
    k[16] = (ax + 10, ay, conf)
    return k


def jump_y(t, release_t=1.0, base=800.0, rise=60.0):
    s = t - release_t
    if -0.35 <= s <= 0:
        return base - rise * np.sin((s + 0.35) / 0.35 * np.pi / 2)
    if 0 < s <= 0.35:
        return base - rise * np.cos(s / 0.35 * np.pi / 2)
    return base


TIMES = [round(k / 30, 4) for k in range(0, 46)]          # 0 … 1.5 s
RELEASE_XY = (300 / W, 500 / H)


def test_picks_person_under_the_ball_not_the_rebounder():
    samples = [(t, [person(150, 700), person(300, jump_y(t))]) for t in TIMES]
    tr = pick_ankles(samples, 1.0, RELEASE_XY, (W, H))
    assert tr is not None
    mids = [p for p in tr.mid if p is not None]
    assert all(abs(x * W - 300) < 1 for x, _ in mids)


def test_ankle_rise_matches_scripted_jump():
    samples = [(t, [person(300, jump_y(t))]) for t in TIMES]
    tr = pick_ankles(samples, 1.0, RELEASE_XY, (W, H))
    assert abs(ankle_rise(tr) * H - 60.0) < 1e-6
    fx, fy = takeoff_feet(tr)
    assert abs(fx * W - 300) < 1e-6 and abs(fy * H - 800) < 1e-6


def test_no_people_returns_none():
    assert pick_ankles([(t, []) for t in TIMES], 1.0, RELEASE_XY, (W, H)) is None


def test_person_far_to_the_side_is_not_the_shooter():
    samples = [(t, [person(20, 800)]) for t in TIMES]
    assert pick_ankles(samples, 1.0, RELEASE_XY, (W, H)) is None


def test_low_confidence_ankles_ignored():
    samples = [(t, [person(300, 800, conf=0.1)]) for t in TIMES]
    assert pick_ankles(samples, 1.0, RELEASE_XY, (W, H)) is None


def test_track_follows_the_shooter_when_people_swap_order():
    samples = [(t, [person(300, jump_y(t)), person(420, 760)][::(-1) ** k]) for k, t in enumerate(TIMES)]
    tr = pick_ankles(samples, 1.0, RELEASE_XY, (W, H))
    assert all(abs(x * W - 300) < 1 for x, _ in (p for p in tr.mid if p is not None))
    assert isinstance(tr, AnkleTrack)


def test_jump_measured_against_takeoff_not_a_walk_in():
    # walks toward the camera first (ankles drift down the frame), then jumps 60 px
    def y(t):
        walk = 700 + 100 * min(1.0, t / 0.55)
        return walk - (800 - jump_y(t))
    samples = [(t, [person(300, y(t))]) for t in TIMES]
    tr = pick_ankles(samples, 1.0, RELEASE_XY, (W, H))
    assert abs(ankle_rise(tr) * H - 60.0) < 3
    assert abs(takeoff_feet(tr)[1] * H - 800) < 3


def test_feet_at_release_are_where_the_feet_are_in_the_air():
    from shottracer.shooter import feet_at_release
    samples = [(t, [person(300 + 100 * t, jump_y(t))]) for t in TIMES]      # drifting right
    tr = pick_ankles(samples, 1.0, RELEASE_XY, (W, H))
    fx, fy = feet_at_release(tr)
    assert abs(fx * W - 400) < 4 and abs(fy * H - (800 - 60)) < 2
