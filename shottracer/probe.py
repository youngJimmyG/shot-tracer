"""Read a clip's format with ffprobe."""
import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction

HDR_TRANSFERS = {"arib-std-b67", "smpte2084"}


@dataclass
class ClipInfo:
    path: str
    width: int          # display orientation (after rotation)
    height: int
    coded_width: int
    coded_height: int
    rotation: int       # degrees clockwise to make the coded picture upright: 0/90/180/270
    duration: float
    avg_fps: float
    hdr: bool
    color_transfer: str
    color_primaries: str
    color_space: str
    pix_fmt: str
    focal_35mm: float | None = None   # lens focal length, 35 mm equivalent, if the phone wrote it


class NotAVideo(ValueError):
    pass


def _rotation(stream: dict) -> int:
    rot = None
    for sd in stream.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = float(sd["rotation"])
    if rot is None and "rotate" in stream.get("tags", {}):
        rot = -float(stream["tags"]["rotate"])  # legacy tag is clockwise; side data is ccw
    if rot is None:
        return 0
    # side-data rotation is counter-clockwise degrees; convert to clockwise turn
    return int(round(-rot)) % 360


def _focal_35mm(data: dict) -> float | None:
    tags = dict(data.get("format", {}).get("tags", {}) or {})
    for st in data.get("streams") or []:
        tags.update(st.get("tags", {}) or {})
    for k, v in tags.items():
        if "focal" in k.lower() and "35" in k:
            try:
                return float(v)
            except ValueError:
                pass
    return None


def probe(path: str) -> ClipInfo:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
         "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True)
    data = json.loads(r.stdout or "{}")
    streams = data.get("streams") or []
    if r.returncode != 0 or not streams:
        raise NotAVideo(f"not a video: {path}")
    s = streams[0]
    cw, ch = int(s["width"]), int(s["height"])
    rot = _rotation(s)
    w, h = (ch, cw) if rot in (90, 270) else (cw, ch)
    fps = float(Fraction(s.get("avg_frame_rate") or "0/1")) if s.get("avg_frame_rate", "0/0") != "0/0" else 0.0
    dur = float(s.get("duration") or data.get("format", {}).get("duration") or 0)
    trc = s.get("color_transfer", "unknown")
    return ClipInfo(
        path=str(path), width=w, height=h, coded_width=cw, coded_height=ch,
        rotation=rot, duration=dur, avg_fps=fps, hdr=trc in HDR_TRANSFERS,
        color_transfer=trc, color_primaries=s.get("color_primaries", "unknown"),
        color_space=s.get("color_space", "unknown"), pix_fmt=s.get("pix_fmt", ""),
        focal_35mm=_focal_35mm(data))
