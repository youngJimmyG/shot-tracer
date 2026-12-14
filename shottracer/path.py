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
class ShotStats:
    """What was measured about one shot. A value is None when it couldn't be measured."""
    method: str                       # "court" (from the court lines) | "ball" (ball as the ruler)
    release_t: float
    apex_t: float
    rim_t: float
    feet: tuple[float, float] | None  # normalized display point between the ankles at takeoff
    jump_in: float | None = None
    distance_ft: float | None = None
    angle_deg: float | None = None
    speed_mph: float | None = None
    peak_ft: float | None = None
    result: str | None = None         # "bucket" | "miss" | None (unsure)


def stats_to_dict(s: ShotStats | None) -> dict | None:
    return None if s is None else asdict(s)


def stats_from_dict(d: dict | None) -> ShotStats | None:
    if not d:
        return None
    opt = lambda k: None if d.get(k) is None else float(d[k])   # noqa: E731
    feet = d.get("feet")
    return ShotStats(method=str(d["method"]), release_t=float(d["release_t"]),
                     apex_t=float(d["apex_t"]), rim_t=float(d["rim_t"]),
                     feet=None if feet is None else (float(feet[0]), float(feet[1])),
                     jump_in=opt("jump_in"), distance_ft=opt("distance_ft"),
                     angle_deg=opt("angle_deg"), speed_mph=opt("speed_mph"),
                     peak_ft=opt("peak_ft"),
                     result=None if d.get("result") is None else str(d["result"]))


@dataclass
class ShotEntry:
    path: ShotPath
    enabled: bool = True
    stats: ShotStats | None = None


@dataclass
class ClipShots:
    """All the shots found in one clip, drawn with one shared style."""
    shots: list[ShotEntry]
    style: Style = field(default_factory=Style)
    show_stats: bool = True
    version: int = 3


def clip_shots_to_dict(c: ClipShots) -> dict:
    return {"version": 3, "style": asdict(c.style), "show_stats": c.show_stats,
            "shots": [{"enabled": e.enabled, "path": path_to_dict(e.path),
                       "stats": stats_to_dict(e.stats)} for e in c.shots]}


def clip_shots_from_dict(d: dict) -> ClipShots:
    if int(d.get("version", 1)) < 2:                     # an old single-path file: one shot
        p = path_from_dict(d)
        return ClipShots(shots=[ShotEntry(p)], style=p.style)
    style = Style(**d.get("style", {}))
    return ClipShots(shots=[ShotEntry(path_from_dict(s["path"]), bool(s.get("enabled", True)),
                                      stats_from_dict(s.get("stats")))
                            for s in d.get("shots", [])], style=style,
                     show_stats=bool(d.get("show_stats", True)))


def save_clip_shots(c: ClipShots, file) -> None:
    with open(file, "w") as fh:
        json.dump(clip_shots_to_dict(c), fh)


def load_clip_shots(file) -> ClipShots:
    with open(file) as fh:
        return clip_shots_from_dict(json.load(fh))
