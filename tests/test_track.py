from helpers import max_error
from shottracer.probe import probe
from shottracer.track import track


def test_tracks_synthetic_ball(sdr_clip):
    obs = track(probe(sdr_clip.path), 0.6, sdr_clip.truth_at(0.6))
    assert max_error(obs, sdr_clip.truth) < 0.02
    assert obs[-1].t > 1.9


def test_stays_on_tapped_ball_with_distractors(distractor_clip):
    obs = track(probe(distractor_clip.path), 0.6, distractor_clip.truth_at(0.6))
    assert max_error(obs, distractor_clip.truth) < 0.02


def test_tap_a_little_off_the_ball_still_locks_on(sdr_clip):
    x, y = sdr_clip.truth_at(0.6)
    obs = track(probe(sdr_clip.path), 0.6, (x + 0.02, y + 0.02))
    assert max_error(obs, sdr_clip.truth) < 0.02


def test_gap_leaves_no_observations_inside_it(gap_clip):
    obs = track(probe(gap_clip.path), 0.6, gap_clip.truth_at(0.6))
    assert not [o for o in obs if 1.05 < o.t < 1.35]
    assert any(o.t > 1.5 for o in obs)


def test_tracks_rotated_hdr_clip(hdr_rotated_clip):
    obs = track(probe(hdr_rotated_clip.path), 0.6, hdr_rotated_clip.truth_at(0.6))
    assert max_error(obs, hdr_rotated_clip.truth) < 0.02
    assert obs[-1].t > 1.9


def test_tap_on_empty_spot_returns_nothing(sdr_clip):
    assert track(probe(sdr_clip.path), 0.6, (0.9, 0.1)) == []
