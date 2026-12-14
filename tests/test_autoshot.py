import subprocess

from helpers import max_error
from make_synthetic import truth_xy
from shottracer.autoshot import trace_shot
from shottracer.probe import probe
from shottracer.shots import Flight


def flight_from_truth(t0, t1, times, offset=0.0, width=20 / 360):
    pts = [(t, *truth_xy(t + offset), width) for t in times if t0 <= t <= t1]
    return Flight(pts)


def test_trace_shot_covers_release_to_end(sdr_clip):
    fl = flight_from_truth(0.9, 1.6, sdr_clip.truth["all_times"])
    p = trace_shot(probe(sdr_clip.path), fl)
    assert p.start_t <= 0.55 and p.end_t >= 1.95
    assert max_error(p.points, sdr_clip.truth) < 0.02


def test_trace_shot_cut_by_clip_start(sdr_clip, tmp_path):
    cut = str(tmp_path / "cut.mov")
    subprocess.run(["ffmpeg", "-v", "error", "-ss", "0.8", "-i", sdr_clip.path, "-c:v", "libx265",
                    "-x265-params", "log-level=error", "-preset", "ultrafast", cut], check=True)
    info = probe(cut)
    times = [t - 0.8 for t in sdr_clip.truth["all_times"] if t >= 0.8]
    fl = flight_from_truth(0.0, 0.5, times, offset=0.8)
    p = trace_shot(info, fl)
    assert p.points and p.start_t < 0.05


def test_trace_shot_stops_at_pass_back(pass_back_clip):
    fl = flight_from_truth(0.9, 1.6, pass_back_clip.truth["all_times"])
    p = trace_shot(probe(pass_back_clip.path), fl)
    assert p.end_t <= 2.001


def test_tracer_ends_where_the_net_catches_the_ball():
    # flight moving ~0.02/frame, then the ball stalls in the net, then falls out of it
    from shottracer.autoshot import cut_at_net
    from shottracer.track import Observation
    flight = [(3.0 + k / 24, 0.45 - 0.004 * k, 0.40 + 0.017 * k, 0.03) for k in range(6)]
    after = [Observation(3.25, 0.426, 0.502), Observation(3.29, 0.422, 0.519),     # still flying
             Observation(3.33, 0.421, 0.520),                                        # caught: stalls
             Observation(3.37, 0.41, 0.55), Observation(3.41, 0.40, 0.58)]           # falls out
    kept = cut_at_net(flight, after)
    assert [o.t for o in kept] == [3.25, 3.29, 3.33]


def test_no_stall_keeps_everything():
    from shottracer.autoshot import cut_at_net
    from shottracer.track import Observation
    flight = [(3.0 + k / 24, 0.45 - 0.004 * k, 0.40 + 0.017 * k, 0.03) for k in range(6)]
    after = [Observation(3.25 + k / 24, 0.45 - 0.004 * (6 + k), 0.40 + 0.017 * (6 + k)) for k in range(4)]
    assert len(cut_at_net(flight, after)) == 4


def test_tracer_starts_at_the_release_not_during_the_shooting_motion():
    from shottracer.autoshot import cut_at_release
    from shottracer.track import Observation

    def flight_xy(t):              # free flight after the release at t = 1.0
        u = t - 1.0
        return 0.6 - 0.05 * u, 0.4 - 1.6 * u + 1.2 * u * u
    flight = [(1.0 + k / 24, *flight_xy(1.0 + k / 24), 0.03) for k in range(1, 9)]
    on_curve = [Observation(1.0, *flight_xy(1.0)), Observation(1.0 - 1 / 24, *flight_xy(1.0 - 1 / 24))]
    in_hands = [Observation(1.0 - k / 24, 0.6, 0.47 + 0.02 * k) for k in range(2, 6)]   # slower, lower
    kept = cut_at_release(flight, sorted(on_curve + in_hands, key=lambda o: o.t))
    assert [round(o.t, 4) for o in kept] == [round(1.0 - 1 / 24, 4), 1.0]


def test_release_cut_keeps_points_that_follow_the_flight():
    from shottracer.autoshot import cut_at_release
    from shottracer.track import Observation

    def xy(t):
        u = t - 1.0
        return 0.6 - 0.05 * u, 0.4 - 1.6 * u + 1.2 * u * u
    flight = [(1.0 + k / 24, *xy(1.0 + k / 24), 0.03) for k in range(1, 9)]
    before = [Observation(1.0 - k / 24, *xy(1.0 - k / 24)) for k in range(3, -1, -1)]
    assert len(cut_at_release(flight, before)) == 4


import pytest  # noqa: E402

from helpers import orange_box, stick_ankles  # noqa: E402
from make_synthetic import Shot3D, behind_shooter_camera, make_court_clip  # noqa: E402


def box_model(img):
    b = orange_box(img)
    return [] if b is None else [(b[0], b[1], b[2], 0.9)]


@pytest.fixture(scope="module")
def court_clip(tmp_path_factory):
    p = str(tmp_path_factory.mktemp("cs") / "court.mov")
    shot = Shot3D(feet=(6.0, 27.0), release_t=1.0, jump_in=14.0)
    cam = behind_shooter_camera()
    from shottracer.probe import video_focal_px
    # film it with the lens the app will assume (no lens metadata in the synthetic clip)
    cam = behind_shooter_camera(f_frac=video_focal_px(24.0, (540, 960)) / 960)
    truth = make_court_clip(p, [shot], [(0.0, cam)])
    return p, truth


def test_shot_stats_on_a_synthetic_court_clip(court_clip):
    from shottracer.autoshot import shot_stats, trace_shot
    from shottracer.ball_model import scan
    from shottracer.probe import probe
    from shottracer.shots import link_flights, pick_shots
    path, truth = court_clip
    info = probe(path)
    frames = scan(info, box_model)
    flights = pick_shots(link_flights(frames))
    assert len(flights) == 1
    p = trace_shot(info, flights[0])
    st = shot_stats(info, flights[0], p, stick_ankles, frames)
    s = truth.shots[0]
    assert st is not None and st.method == "ball"
    assert abs(st.distance_ft - s.dist) <= 2.5
    assert abs(st.peak_ft - s.peak) <= 2.0
    assert abs(st.angle_deg - s.angle_deg) <= 6.0
    assert abs(st.speed_mph - s.speed_mph) <= 2.5
    assert st.jump_in is not None and abs(st.jump_in - s.jump_in) <= 5.0
    assert st.result == "bucket"


def test_shot_stats_survives_a_broken_pose_model(court_clip):
    from shottracer.autoshot import shot_stats, trace_shot
    from shottracer.ball_model import scan
    from shottracer.probe import probe
    from shottracer.shots import link_flights, pick_shots
    path, _ = court_clip
    info = probe(path)
    frames = scan(info, box_model)
    fl = pick_shots(link_flights(frames))[0]

    def broken(img):
        raise RuntimeError("pose model failed")
    st = shot_stats(info, fl, trace_shot(info, fl), broken, frames)
    assert st is not None and st.jump_in is None and st.peak_ft is not None


def test_flight_seen_in_the_hands_and_after_the_net_is_trimmed():
    from shottracer.autoshot import trim_flight
    pts = []
    for k in range(15):                     # in the hands: rising slowly, in a straight line
        t = k / 30
        pts.append((t, 0.6, 0.6 - 0.15 * t, 0.05))
    t_rel, y_rel = 0.5, 0.6 - 0.075
    for k in range(1, 40):                  # free flight
        s = k / 30
        pts.append((t_rel + s, 0.6 - 0.12 * s, y_rel - 0.9 * s + 0.6 * s * s, 0.04))
    end_t = pts[-1][0]
    for k in range(1, 4):                   # caught by the net: barely moves
        pts.append((end_t + k / 30, pts[-1][1], pts[-1][2] + 0.002, 0.03))
    for k in range(1, 12):                  # then drops out and rolls away
        pts.append((pts[-1][0] + 1 / 30, pts[-1][1] + 0.01, pts[-1][2] + 0.02, 0.03))
    a, b = trim_flight(pts)
    assert abs(pts[a][0] - t_rel) <= 1 / 30 + 1e-9
    assert end_t - 1e-9 <= pts[b][0] <= end_t + 1 / 30 + 1e-9


def _arc_path(t0, rim=(0.375, 0.51), overshoot=0.0):
    """A shot from the right down into the rim; overshoot: how much farther past it the
    tracer runs (s), carrying on down and to the left like a ball the detector kept seeing."""
    from shottracer.path import PathPoint, ShotPath
    pts = []
    for k in range(37):
        u = k / 36
        pts.append(PathPoint(t0 + 1.2 * u, rim[0] + 0.25 * (1 - u), rim[1] - 1.1 * u * (1 - u) + 0.0 * u, "detected"))
    k = 1
    while k / 30 <= overshoot + 1e-9:
        pts.append(PathPoint(pts[-1].t + 1 / 30, pts[-1].x - 0.008, pts[-1].y + 0.016, "detected"))
        k += 1
    return ShotPath(pts[0].t, pts[-1].t, pts)


def test_shot_running_past_the_rim_is_cut_where_the_other_shots_ended():
    from shottracer.autoshot import snap_to_rim
    a, b, c = _arc_path(2.0), _arc_path(7.0, overshoot=0.5), _arc_path(13.0, rim=(0.374, 0.53))
    out = snap_to_rim([a, b, c])
    assert out[0] is a and out[2] is c
    assert abs(out[1].end_t - 8.2) < 0.05
    assert abs(out[1].points[-1].x - 0.375) < 0.01 and out[1].points[-1].t == out[1].end_t


def test_rim_needs_two_shots_that_agree():
    from shottracer.autoshot import snap_to_rim
    a, b = _arc_path(2.0), _arc_path(7.0, overshoot=0.5)
    assert snap_to_rim([b]) == [b]
    far = _arc_path(13.0, rim=(0.7, 0.3))
    assert snap_to_rim([b, far])[0] is b                 # the two ends disagree: no rim known


def test_shot_that_never_reaches_the_rim_spot_is_left_alone():
    from shottracer.autoshot import snap_to_rim
    a, c = _arc_path(2.0), _arc_path(13.0)
    other = _arc_path(7.0, rim=(0.8, 0.6), overshoot=0.3)
    assert snap_to_rim([a, other, c])[1] is other


def test_tracer_stops_where_the_ball_was_lost_not_where_something_else_turns_up():
    # lost at the rim; 0.45 s later the tracker finds something orange far below
    from shottracer.autoshot import cut_at_net
    from shottracer.track import Observation
    flight = [(3.0 + k / 24, 0.42 - 0.005 * k, 0.40 + 0.017 * k, 0.03) for k in range(6)]
    after = [Observation(3.25, 0.393, 0.502), Observation(3.70, 0.482, 0.709)]   # 3.25: still flying
    assert [o.t for o in cut_at_net(flight, after)] == [3.25]


def test_tracers_lost_just_past_the_top_are_not_taken_for_the_rim():
    # shots 2 and 3 lost the ball soon after the top of the arc, at the same spot; shot 1 went
    # all the way to the rim. The early spot must not count as the rim.
    from shottracer.autoshot import snap_to_rim
    from shottracer.path import ShotPath
    full = _arc_path(2.0)
    def lost(t0):
        p = _arc_path(t0)
        keep = [q for q in p.points if q.t <= t0 + 0.75]
        return ShotPath(keep[0].t, keep[-1].t, keep)
    a, b, c = full, lost(7.0), lost(13.0)
    out = snap_to_rim([a, b, c])
    assert out[0] is a


def test_tracer_lost_early_is_carried_on_to_the_rim_along_its_arc():
    from shottracer.autoshot import snap_to_rim
    from shottracer.path import ShotPath
    full = _arc_path(2.0)
    p = _arc_path(7.0)
    keep = [q for q in p.points if q.t <= 7.75]
    lost = ShotPath(keep[0].t, keep[-1].t, keep)
    out = snap_to_rim([full, lost])
    e = out[1].points[-1]
    assert abs(e.x - 0.375) < 0.005 and abs(e.y - 0.51) < 0.005
    assert abs(out[1].end_t - 8.2) < 0.05 and all(q.source == "fitted" for q in out[1].points[len(keep):])


def test_lost_tracer_whose_arc_misses_the_rim_is_left_alone():
    from shottracer.autoshot import snap_to_rim
    from shottracer.path import ShotPath
    full = _arc_path(2.0)
    p = _arc_path(7.0, rim=(0.75, 0.4))
    keep = [q for q in p.points if q.t <= 7.75]
    lost = ShotPath(keep[0].t, keep[-1].t, keep)
    assert snap_to_rim([full, lost])[1] is lost
