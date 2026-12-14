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


FOCAL_KEY = b"com.apple.quicktime.camera.focal_length.35mm_equivalent"


def _moov(path: str, limit: int = 64 << 20) -> bytes:
    """The file's moov box (the index, where the iPhone puts its camera details)."""
    with open(path, "rb") as fh:
        while True:
            head = fh.read(8)
            if len(head) < 8:
                return b""
            size, kind = int.from_bytes(head[:4], "big"), head[4:]
            if size == 1:
                size = int.from_bytes(fh.read(8), "big")
                body = size - 16
            else:
                body = size - 8
            if size == 0 or body < 0:
                return b""
            if kind == b"moov":
                return fh.read(min(body, limit))
            fh.seek(body, 1)


def _mov_focal_35mm(path: str) -> float | None:
    """The iPhone's lens focal length (35 mm equivalent), from the video track's keys/ilst."""
    try:
        moov = _moov(path)
    except OSError:
        return None
    i = moov.find(FOCAL_KEY)
    if i < 0:
        return None
    k = moov.rfind(b"keys", 0, i)
    if k < 0:
        return None
    count = int.from_bytes(moov[k + 8:k + 12], "big")
    pos, index = k + 12, None
    for n in range(1, count + 1):
        ln = int.from_bytes(moov[pos:pos + 4], "big")
        if moov[pos + 8:pos + ln] == FOCAL_KEY:
            index = n
        pos += ln
    il = moov.find(b"ilst", pos - 4)
    if index is None or il < 0:
        return None
    end = il - 4 + int.from_bytes(moov[il - 4:il], "big")
    pos = il + 4
    while pos + 8 <= end:
        ln = int.from_bytes(moov[pos:pos + 4], "big")
        if ln < 8:
            break
        if int.from_bytes(moov[pos + 4:pos + 8], "big") == index and moov[pos + 12:pos + 16] == b"data":
            kind = int.from_bytes(moov[pos + 17:pos + 20], "big")
            raw = moov[pos + 24:pos + ln]
            if kind in (21, 22) and 1 <= len(raw) <= 8:       # big-endian signed / unsigned int
                return float(int.from_bytes(raw, "big", signed=kind == 21))
            if kind == 23 and len(raw) == 4:                   # float32
                import struct
                return float(struct.unpack(">f", raw)[0])
            if kind == 1:                                      # text
                try:
                    return float(raw.decode())
                except ValueError:
                    return None
            return None
        pos += ln
    return None


PHOTO_LONG_MM = 34.6   # long edge of the 4:3 frame on a 43.27 mm (35 mm film) diagonal
VIDEO_CROP = 1.13      # iPhone video (stabilized 16:9) is cropped in this much from the photo view
DEFAULT_35MM = 24.0    # the 1× main camera, when a clip doesn't say which lens


def video_focal_px(focal_35mm: float, size: tuple[int, int]) -> float:
    """Lens focal length in pixels for an iPhone video picture of this size. The phone tags the
    lens's photo 35 mm equivalent; the video frame is a cropped part of that photo view.
    Set from two of Michael's shots: IMG_3966 (he stood ~24 ft out; reads ~25 ft) and
    hoop-04 (past the 23.75 ft NBA line; reads ~23 ft). They disagree by ~11%, so this
    splits the difference."""
    return focal_35mm / PHOTO_LONG_MM * max(size) * VIDEO_CROP


def focal_px(info: "ClipInfo", size: tuple[int, int]) -> float:
    return video_focal_px(info.focal_35mm or DEFAULT_35MM, size)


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
        focal_35mm=_focal_35mm(data) or _mov_focal_35mm(str(path)))
