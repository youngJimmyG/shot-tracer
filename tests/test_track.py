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


def test_follows_ball_across_a_brown_wood_background(wood_clip):
    obs = track(probe(wood_clip.path), 0.6, wood_clip.truth_at(0.6))
    assert max_error(obs, wood_clip.truth) < 0.02
    assert obs[-1].t > 1.9
    assert any(1.0 < o.t < 1.4 for o in obs)       # through the band near the apex


def test_does_not_latch_onto_parked_balls_after_the_shot(distractor_clip):
    obs = track(probe(distractor_clip.path), 0.6, distractor_clip.truth_at(0.6))
    assert obs[-1].t < 2.05


def test_dull_ball_split_by_seams_is_tracked_as_one_ball(seams_clip):
    obs = track(probe(seams_clip.path), 0.6, seams_clip.truth_at(0.6))
    assert len(obs) > 30
    assert max_error(obs, seams_clip.truth) < 0.02


def test_stops_instead_of_following_a_ball_going_back_the_other_way(pass_back_clip):
    obs = track(probe(pass_back_clip.path), 0.6, pass_back_clip.truth_at(0.6))
    assert obs[-1].t <= 2.001
    assert max_error(obs, pass_back_clip.truth) < 0.02


def test_does_not_jump_to_a_far_ball_after_losing_the_shot(late_ball_clip):
    obs = track(probe(late_ball_clip.path), 0.6, late_ball_clip.truth_at(0.6))
    assert obs[-1].t <= 2.001


def test_search_radius_is_capped_however_long_the_ball_is_hidden():
    from shottracer.track import search_radius
    assert search_radius(540, n_hist=10, speed=900, since=0.6) <= 0.15 * 540
    assert search_radius(540, n_hist=10, speed=900, since=0.02) >= 0.05 * 540


def test_step_must_match_the_flight_in_direction_and_length():
    from shottracer.track import consistent_step
    assert consistent_step(10, 10, 10, 11)           # on course
    assert not consistent_step(-10, 10, 10, 10)      # turned around
    assert not consistent_step(50, 55, 10, 11)       # jumped 5x too far (onto a hand)
    assert not consistent_step(1, 1, 10, 11)         # barely moved while flight says it should
    assert consistent_step(1, 0, 0.5, 0.3)           # tiny steps: too small to judge


def test_track_backward_reaches_the_release(sdr_clip):
    obs = track(probe(sdr_clip.path), 1.2, sdr_clip.truth_at(1.2), backward=True, max_seconds=1.5)
    assert min(o.t for o in obs) <= 0.55
    assert max_error(obs, sdr_clip.truth) < 0.02
    assert [o.t for o in obs] == sorted(o.t for o in obs)
