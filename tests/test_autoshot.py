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
