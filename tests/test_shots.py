import numpy as np

from shottracer.ball_model import FrameDets
from shottracer.shots import link_flights, pick_shots

FPS = 30


def arc(t0, dur=1.0, x0=0.6, x1=0.3, y0=0.6, top=0.2, y1=0.3):
    """Points of a ball flight: (t, x, y). Quadratic in y through y0 → top → y1."""
    n = int(dur * FPS)
    ts = t0 + np.arange(n + 1) / FPS
    u = np.linspace(0, 1, n + 1)
    # fit y(u) = a u^2 + b u + c through (0, y0), (um, top), (1, y1) with um chosen so top is the min
    c = y0
    b = -2 * (y0 - top) * (1 + np.sqrt((y1 - top) / (y0 - top)))
    a = y1 - y0 - b
    ys = a * u ** 2 + b * u + c
    xs = x0 + (x1 - x0) * u
    return list(zip(ts, xs, ys))


def frames(*tracks, t_end=None, skip=()):
    pts = {}
    for tr in tracks:
        for t, x, y in tr:
            k = round(t, 4)
            if any(a <= t <= b for a, b in skip):
                continue
            pts.setdefault(k, []).append((x, y, 0.02, 0.8))
    keys = sorted(pts)
    return [FrameDets(k, pts[k]) for k in keys]


def test_rising_arc_is_a_shot():
    assert len(pick_shots(link_flights(frames(arc(1.0))))) == 1


def test_low_pass_is_not_a_shot():
    assert pick_shots(link_flights(frames(arc(1.0, y0=0.8, top=0.5, y1=0.7)))) == []


def test_parked_ball_is_not_a_shot():
    parked = [(1 + k / FPS, 0.4, 0.8) for k in range(90)]
    assert pick_shots(link_flights(frames(parked))) == []


def test_two_balls_in_the_air_link_separately():
    shot = arc(1.0)
    pass_ = arc(1.0, x0=0.2, x1=0.8, y0=0.85, top=0.6, y1=0.8)
    flights = link_flights(frames(shot, pass_))
    assert len([f for f in flights if len(f.points) >= 8]) == 2
    assert len(pick_shots(flights)) == 1


def test_more_than_five_keeps_five_tallest_in_time_order():
    tops = [0.30, 0.10, 0.34, 0.14, 0.22, 0.18, 0.26]
    tracks = [arc(1.0 + 2 * i, top=tp, y1=tp + 0.1) for i, tp in enumerate(tops)]
    shots = pick_shots(link_flights(frames(*tracks)))
    assert len(shots) == 5
    assert sorted(round(s.top, 2) for s in shots) == [0.10, 0.14, 0.18, 0.22, 0.26]
    assert [s.start_t for s in shots] == sorted(s.start_t for s in shots)


def test_short_gap_does_not_split_a_flight():
    flights = link_flights(frames(arc(1.0), skip=[(1.4, 1.53)]))
    assert len([f for f in flights if len(f.points) >= 8]) == 1


def test_flight_properties():
    f = pick_shots(link_flights(frames(arc(1.0))))[0]
    assert abs(f.start_t - 1.0) < 1e-6 and abs(f.end_t - 2.0) < 1e-6 and abs(f.top - 0.2) < 0.01


def test_ball_leaving_the_top_of_the_frame_is_one_shot():
    # rises out of the top (y < 0 isn't seen), comes back down into the frame to the rim
    full = arc(1.0, dur=1.6, x0=0.62, x1=0.45, y0=0.4, top=-0.25, y1=0.25)
    seen = [(t, x, y) for t, x, y in full if y >= 0.02]
    shots = pick_shots(link_flights(frames(seen)))
    assert len(shots) == 1
    assert abs(shots[0].start_t - seen[0][0]) < 1e-6 and abs(shots[0].end_t - seen[-1][0]) < 1e-6


def test_two_different_balls_at_the_top_far_apart_in_time_stay_separate():
    a = [(1.0 + k / FPS, 0.6, 0.3 - 0.05 * k) for k in range(6)]          # leaves the top
    b = [(4.0 + k / FPS, 0.5, 0.02 + 0.03 * k) for k in range(10)]        # 3 s later, comes in
    flights = [f for f in link_flights(frames(a, b)) if len(f.points) >= 5]
    assert len(flights) == 2


from shottracer.shots import Flight, join_off_screen  # noqa: E402


def _ballistic(t0, t1, x0, vx, y0, vy, g=1.6, ax=0.0, dt=1 / 30):
    pts, k = [], 0
    while t0 + k * dt <= t1 + 1e-9:
        u = k * dt
        pts.append((t0 + u, x0 + vx * u + 0.5 * ax * u * u, y0 + vy * u + 0.5 * g * u * u, 0.02))
        k += 1
    return pts


def _split_left(shift_y=0.0, mirror=False):
    # the phone pans with the ball, so on screen it swings out past the left edge and back
    full = _ballistic(0.0, 1.4, 0.30, -1.4, 0.80, -1.6, ax=2.4)   # out of view 0.28–0.88 s
    if mirror:
        full = [(t, 1 - x, y, w) for t, x, y, w in full]
    inside = [p for p in full if 0.0 < p[1] < 1.0 and 0.0 < p[2] < 1.0]
    first = [p for p in inside if p[0] < 0.5]
    second = [(t, x, y + shift_y, w) for t, x, y, w in inside if p_after(t, first)]
    return Flight(first), Flight(second)


def p_after(t, first):
    return t > first[-1][0] + 1e-9


def test_ball_leaving_the_left_edge_and_returning_is_one_shot():
    a, b = _split_left()
    assert b.points and b.start_t - a.end_t > 0.1                 # really was out of view
    out = join_off_screen([a, b])
    assert len(out) == 1 and len(out[0].points) == len(a.points) + len(b.points)


def test_ball_leaving_the_right_edge_and_returning_is_one_shot():
    a, b = _split_left(mirror=True)
    out = join_off_screen([a, b])
    assert len(out) == 1 and len(out[0].points) == len(a.points) + len(b.points)


def test_reentry_far_from_the_predicted_path_stays_separate():
    a, b = _split_left(shift_y=0.4)
    assert len(join_off_screen([a, b])) == 2


def test_ball_leaving_the_bottom_edge_is_not_joined():
    a = Flight(_ballistic(0.0, 0.3, 0.5, 0.0, 0.80, 0.4))          # falls out the bottom
    b = Flight(_ballistic(0.6, 0.9, 0.5, 0.0, 0.97, -0.6))         # something comes back up
    assert a.points[-1][2] > 0.92
    assert len(join_off_screen([a, b])) == 2
