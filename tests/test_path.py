import json

from shottracer.path import PathPoint, ShotPath, Style, load_path, path_to_dict, save_path


def sample_path():
    return ShotPath(start_t=0.5, end_t=0.6,
                    points=[PathPoint(0.5, 0.2, 0.7, "detected"), PathPoint(0.6, 0.3, 0.5, "fitted")],
                    style=Style(name="glow", color="#33ccff", width=0.01))


def test_json_round_trip(tmp_path):
    save_path(sample_path(), tmp_path / "p.json")
    assert load_path(tmp_path / "p.json") == sample_path()


def test_json_has_version_and_sport(tmp_path):
    save_path(sample_path(), tmp_path / "p.json")
    d = json.loads((tmp_path / "p.json").read_text())
    assert d["version"] == 1 and d["sport"] == "basketball"
    assert d["points"][0] == {"t": 0.5, "x": 0.2, "y": 0.7, "source": "detected"}


def test_defaults():
    p = ShotPath(start_t=0, end_t=0, points=[])
    assert p.style == Style("broadcast", "#ff6a1a", 0.008)


def test_old_path_json_without_hold_fade_loads_with_defaults(tmp_path):
    f = tmp_path / "old.json"
    f.write_text('{"start_t": 0, "end_t": 1, "points": [], "style": {"name": "glow", "color": "#ffffff", "width": 0.01}}')
    s = load_path(f).style
    assert (s.hold, s.fade) == (1.0, 1.0) and s.name == "glow"


def test_round_trip_clip_shots(tmp_path):
    from shottracer.path import ClipShots, ShotEntry, load_clip_shots, save_clip_shots
    c = ClipShots(shots=[ShotEntry(sample_path()), ShotEntry(sample_path(), enabled=False)],
                  style=Style(name="glow", hold=0.5, fade=2.0))
    save_clip_shots(c, tmp_path / "s.json")
    assert load_clip_shots(tmp_path / "s.json") == c
    assert json.loads((tmp_path / "s.json").read_text())["version"] == 3


def test_v1_file_loads_as_one_shot(tmp_path):
    from shottracer.path import load_clip_shots
    save_path(sample_path(), tmp_path / "p.json")
    c = load_clip_shots(tmp_path / "p.json")
    assert len(c.shots) == 1 and c.shots[0].enabled and c.style == sample_path().style


from shottracer.path import (ClipShots, ShotEntry, ShotStats, Style,  # noqa: E402
                             clip_shots_from_dict, clip_shots_to_dict)


def _stats():
    return ShotStats(method="court", release_t=1.0, apex_t=1.6, rim_t=2.2, feet=(0.8, 0.86),
                     jump_in=12.5, distance_ft=24.1, angle_deg=52.0, speed_mph=21.3,
                     peak_ft=16.2, result="bucket")


def _path():
    return ShotPath(1.0, 2.2, [PathPoint(1.0, 0.5, 0.5, "detected"), PathPoint(2.2, 0.4, 0.3, "fitted")])


def test_v3_round_trip_keeps_stats_and_switch():
    c = ClipShots([ShotEntry(_path(), True, _stats()), ShotEntry(_path(), False, None)],
                  Style(), show_stats=False)
    d = clip_shots_to_dict(c)
    assert d["version"] == 3
    back = clip_shots_from_dict(d)
    assert back.show_stats is False
    assert back.shots[0].stats == _stats() and isinstance(back.shots[0].stats.feet, tuple)
    assert back.shots[1].stats is None and back.shots[1].enabled is False


def test_v2_file_loads_without_stats():
    d = {"version": 2, "style": {}, "shots": [{"enabled": True, "path": path_to_dict(_path())}]}
    c = clip_shots_from_dict(d)
    assert c.show_stats is True and c.shots[0].stats is None


def test_v1_file_still_loads_as_one_shot():
    c = clip_shots_from_dict(path_to_dict(_path()))
    assert len(c.shots) == 1 and c.shots[0].stats is None


def test_stats_with_unknown_values_round_trip():
    s = ShotStats(method="ball", release_t=1.0, apex_t=1.5, rim_t=2.0, feet=None)
    c = ClipShots([ShotEntry(_path(), True, s)])
    assert clip_shots_from_dict(clip_shots_to_dict(c)).shots[0].stats == s
