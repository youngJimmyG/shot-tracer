import json

from shottracer.path import PathPoint, ShotPath, Style, load_path, save_path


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
