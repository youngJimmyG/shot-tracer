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
