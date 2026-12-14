import numpy as np

from helpers import orange_center
from shottracer.probe import probe
from shottracer.proxy import iter_proxy


def test_proxy_frames_are_upright_and_scaled(hdr_rotated_clip):
    frames = list(iter_proxy(probe(hdr_rotated_clip.path), long_edge=320))
    h, w = frames[0].image.shape[:2]
    assert (w, h) == (180, 320)
    assert frames[0].image.dtype == np.uint8


def test_proxy_timestamps_come_from_the_file(vfr_clip):
    ts = [f.t for f in iter_proxy(probe(vfr_clip.path))]
    assert ts == sorted(ts)
    assert len(ts) == len(vfr_clip.truth["all_times"])
    assert abs(ts[-1] - vfr_clip.truth["last_pts"]) < 0.002


def test_ball_is_where_truth_says_in_rotated_clip(hdr_rotated_clip):
    for f in iter_proxy(probe(hdr_rotated_clip.path)):
        if 0.6 <= f.t <= 1.9:
            c = orange_center(f.image)
            tx, ty = hdr_rotated_clip.truth_at(f.t)
            assert c is not None
            assert abs(c[0] - tx) < 0.02 and abs(c[1] - ty) < 0.02


def test_window_limits_frames(sdr_clip):
    ts = [f.t for f in iter_proxy(probe(sdr_clip.path), t0=1.0, t1=1.5)]
    assert ts and ts[0] >= 0.99 and ts[-1] <= 1.51
