import numpy as np
import pytest

from make_synthetic import Shot3D, behind_shooter_camera
from shottracer.path import PathPoint, ShotPath, ShotStats
from shottracer.shooter import AnkleTrack
from shottracer.stats import BALL_FT, bucket_or_miss, fit_flight, label, measure
from shottracer.track import Observation

SIZE = (540, 960)
FPS = 30


def scene(feet=(6.0, 27.0), angle=50.0, jump=12.0, f_frac=0.75, eye=(9.0, 40.0, 5.0), noise=1.0,
          seed=0, bucket=True, box_scale=1.12):
    """box_scale: the detector's boxes run this much wider than the ball (measured on real clips)."""
    s = Shot3D(feet=feet, release_t=1.0, angle_deg=angle, jump_in=jump, bucket=bucket)
    cam = behind_shooter_camera(SIZE, eye=eye, f_frac=f_frac)
    rng = np.random.default_rng(seed)
    W, H = SIZE
    boxes = []
    t = s.release_t
    while t <= s.rim_t + 1e-9:
        b = s.ball(t)
        c = cam.project(b)[0]
        w = box_scale * cam.K[0, 0] * BALL_FT / cam.depth(b)[0]
        if 0 <= c[0] < W and 0 <= c[1] < H:
            c = c + rng.normal(0, noise, 2)
            boxes.append((t, c[0] / W, c[1] / H, (w + rng.normal(0, noise)) / W))
        t = round(t + 1 / FPS, 6)
    times = [round(k / FPS, 6) for k in range(int(0.3 * FPS), int(1.6 * FPS))]
    left, right = [], []
    for tt in times:
        la, ra = (cam.project(a)[0] for a in s.ankles(tt))
        left.append((la[0] / W, la[1] / H))
        right.append((ra[0] / W, ra[1] / H))
    ankles = AnkleTrack(times, left, right, s.release_t)
    rel = cam.project(s.ball(s.release_t))[0]
    rim = cam.project(s.ball(s.rim_t))[0]
    path = ShotPath(s.release_t, s.rim_t, [PathPoint(s.release_t, rel[0] / W, rel[1] / H, "detected"),
                                          PathPoint(s.rim_t, rim[0] / W, rim[1] / H, "detected")])
    after = []
    tt = s.rim_t
    while tt <= s.rim_t + 0.6:
        tt = round(tt + 1 / FPS, 6)
        b = s.ball(tt)
        c = cam.project(b)[0]
        after.append(Observation(tt, c[0] / W, c[1] / H))
    return s, cam, boxes, ankles, path, after


def check(st: ShotStats, s: Shot3D):
    assert abs(st.distance_ft - s.dist) <= 2.0
    assert abs(st.peak_ft - s.peak) <= 2.0
    assert abs(st.angle_deg - s.angle_deg) <= 5.0
    assert abs(st.speed_mph - s.speed_mph) <= 2.0
    assert abs(st.jump_in - s.jump_in) <= 4.0


@pytest.mark.parametrize("kw", [{}, {"f_frac": 0.36, "eye": (6.0, 36.0, 5.0)},          # 0.5x lens
                                {"feet": (4.0, 31.0), "angle": 46.0, "jump": 20.0},
                                {"feet": (7.0, 26.0), "angle": 50.0, "jump": 16.0},
                                {"feet": (2.0, 15.0), "angle": 55.0, "jump": 6.0, "eye": (6.0, 26.0, 5.0)}])
def test_ball_method_within_targets(kw):
    s, cam, boxes, ankles, path, after = scene(**kw)
    st = measure(path, boxes, ankles, after, SIZE, cam.K[0, 0])
    assert st.method == "ball"
    check(st, s)
    assert st.result == "bucket"


def test_works_when_apex_is_off_frame():
    s, cam, boxes, ankles, path, after = scene(eye=(8.0, 36.0, 4.5), f_frac=1.3)
    assert len(boxes) < 0.6 * (s.rim_t - s.release_t) * FPS          # the top of the arc isn't seen
    st = measure(path, boxes, None, after, SIZE, cam.K[0, 0])
    assert abs(st.peak_ft - s.peak) <= 2.0
    assert abs(st.angle_deg - s.angle_deg) <= 5.0
    assert abs(st.speed_mph - s.speed_mph) <= 2.0


@pytest.mark.parametrize("box_scale", [1.0, 1.12, 1.25])
def test_box_size_bias_is_learned(box_scale):
    s, cam, boxes, ankles, path, after = scene(box_scale=box_scale)
    check(measure(path, boxes, ankles, after, SIZE, cam.K[0, 0]), s)


def test_noise_free_fit_is_exact():
    s, cam, boxes, *_ = scene(noise=0.0)
    fl = fit_flight(boxes, SIZE, cam.K[0, 0])
    assert abs(fl.f_px / cam.K[0, 0] - 1) < 1e-3 and fl.rms_px < 0.05


def test_unknown_lens_uses_the_main_camera():
    from shottracer.probe import video_focal_px
    s, cam, boxes, ankles, path, after = scene(f_frac=video_focal_px(24.0, SIZE) / max(SIZE))
    st = measure(path, boxes, ankles, after, SIZE)
    check(st, s)


def test_bucket_when_ball_drops_through():
    *_, path, after = scene()
    w = 14 / SIZE[0]
    assert bucket_or_miss(path.points[-1], after, w, SIZE) == "bucket"


def test_miss_when_it_bounces_out():
    s, cam, boxes, ankles, path, after = scene(bucket=False)
    w = 14 / SIZE[0]
    assert bucket_or_miss(path.points[-1], after, w, SIZE) == "miss"


def test_unsure_gives_no_result():
    *_, path, after = scene()
    w = 14 / SIZE[0]
    assert bucket_or_miss(path.points[-1], after[:2], w, SIZE) is None
    assert bucket_or_miss(path.points[-1], [], w, SIZE) is None


def test_no_shooter_keeps_arc_stats_drops_jump_and_distance():
    s, cam, boxes, ankles, path, after = scene()
    st = measure(path, boxes, None, after, SIZE, cam.K[0, 0])
    assert st.jump_in is None and st.distance_ft is None and st.feet is None
    assert abs(st.peak_ft - s.peak) <= 2.0 and abs(st.angle_deg - s.angle_deg) <= 5.0


def test_too_few_boxes_gives_no_arc_stats():
    s, cam, boxes, ankles, path, after = scene()
    st = measure(path, boxes[:4], ankles, after, SIZE, cam.K[0, 0])
    assert st.angle_deg is None and st.speed_mph is None and st.peak_ft is None and st.distance_ft is None


def test_nonsense_values_dropped():
    st = ShotStats("ball", 1, 1.5, 2, (0.5, 0.9), jump_in=70, distance_ft=80, angle_deg=85,
                   speed_mph=60, peak_ft=40, result="bucket")
    assert label(st) == {"result": "Bucket"}


def test_labels():
    st = ShotStats("ball", 1, 1.5, 2, (0.5, 0.9), jump_in=12.4, distance_ft=23.6, angle_deg=51.7,
                   speed_mph=20.8, peak_ft=16.3, result="bucket")
    assert label(st) == {"jump": "↑ 12″ jump", "dist": "24 ft", "angle": "52°", "speed": "21 mph",
                         "peak": "peak 16 ft", "result": "Bucket"}
    st.result, st.jump_in = "miss", None
    assert label(st) == {"dist": "24 ft", "angle": "52°", "speed": "21 mph", "peak": "peak 16 ft",
                         "result": "Miss"}


def test_bucket_seen_by_the_detector_after_the_tracker_loses_it():
    s, cam, boxes, ankles, path, after = scene()
    from shottracer.ball_model import FrameDets
    rim = path.points[-1]
    W, H = SIZE
    w = 18 / W
    frames = [FrameDets(rim.t + k / FPS, [(rim.x + 0.2 * w, rim.y + k * 0.25 * w * W / H, w, 0.5),
                                          (0.9, 0.9, w, 0.6)])           # a ball parked on the floor
              for k in range(1, 20)]
    st = measure(path, boxes, ankles, after[:1], SIZE, cam.K[0, 0], frames)
    assert st.result == "bucket"


def test_parked_ball_under_the_rim_is_not_a_bucket():
    s, cam, boxes, ankles, path, after = scene()
    from shottracer.ball_model import FrameDets
    rim = path.points[-1]
    w = 18 / SIZE[0]
    frames = [FrameDets(rim.t + k / FPS, [(rim.x, rim.y + 0.1, w, 0.6)]) for k in range(1, 20)]
    st = measure(path, boxes, ankles, after[:1], SIZE, cam.K[0, 0], frames)
    assert st.result is None


def test_tracer_that_never_reached_the_rim_gets_no_distance_or_result():
    from shottracer.path import ShotPath
    s, cam, boxes, ankles, path, after = scene()
    pts = [path.points[0]]
    mid = s.release_t + 0.55 * (s.rim_t - s.release_t)            # lost just past the top
    W, H = SIZE
    c = cam.project(s.ball(mid))[0]
    pts.append(type(pts[0])(mid, c[0] / W, c[1] / H, "detected"))
    short = ShotPath(s.release_t, mid, pts)
    st = measure(short, [b for b in boxes if b[0] <= mid], ankles, after, SIZE, cam.K[0, 0])
    assert st.distance_ft is None and st.result is None
    assert st.angle_deg is not None
