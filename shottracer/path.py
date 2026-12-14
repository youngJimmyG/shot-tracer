"""The traced shot, as plain data that the web page and a future iPhone app can share."""
import json
from dataclasses import asdict, dataclass, field


@dataclass
class PathPoint:
    t: float
    x: float          # normalized display coords, origin top-left
    y: float
    source: str       # "detected" | "fitted"


@dataclass
class Style:
    name: str = "broadcast"   # "broadcast" | "glow"
    color: str = "#ff6a1a"
    width: float = 0.008      # fraction of display width
    hold: float = 1.0         # seconds the finished tracer stays after the ball reaches the rim
    fade: float = 1.0         # seconds it takes to dissolve after that


@dataclass
class ShotPath:
    start_t: float
    end_t: float
    points: list[PathPoint]
    style: Style = field(default_factory=Style)
    version: int = 1
    sport: str = "basketball"


def path_to_dict(p: ShotPath) -> dict:
    return asdict(p)


def path_from_dict(d: dict) -> ShotPath:
    return ShotPath(
        start_t=float(d["start_t"]), end_t=float(d["end_t"]),
        points=[PathPoint(float(q["t"]), float(q["x"]), float(q["y"]), str(q["source"]))
                for q in d.get("points", [])],
        style=Style(**d.get("style", {})),
        version=int(d.get("version", 1)), sport=str(d.get("sport", "basketball")))


def save_path(p: ShotPath, file) -> None:
    with open(file, "w") as fh:
        json.dump(path_to_dict(p), fh)


def load_path(file) -> ShotPath:
    with open(file) as fh:
        return path_from_dict(json.load(fh))


@dataclass
class ShotEntry:
    path: ShotPath
    enabled: bool = True


@dataclass
class ClipShots:
    """All the shots found in one clip, drawn with one shared style."""
    shots: list[ShotEntry]
    style: Style = field(default_factory=Style)
    version: int = 2


def clip_shots_to_dict(c: ClipShots) -> dict:
    return {"version": 2, "style": asdict(c.style),
            "shots": [{"enabled": e.enabled, "path": path_to_dict(e.path)} for e in c.shots]}


def clip_shots_from_dict(d: dict) -> ClipShots:
    if int(d.get("version", 1)) < 2:                     # an old single-path file: one shot
        p = path_from_dict(d)
        return ClipShots(shots=[ShotEntry(p)], style=p.style)
    style = Style(**d.get("style", {}))
    return ClipShots(shots=[ShotEntry(path_from_dict(s["path"]), bool(s.get("enabled", True)))
                            for s in d.get("shots", [])], style=style)


def save_clip_shots(c: ClipShots, file) -> None:
    with open(file, "w") as fh:
        json.dump(clip_shots_to_dict(c), fh)


def load_clip_shots(file) -> ClipShots:
    with open(file) as fh:
        return clip_shots_from_dict(json.load(fh))
