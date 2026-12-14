"""A light, upright, SDR H.264 copy of the clip that plays in iPhone Safari, on the
same timeline as the source so a tap's time maps straight back."""
import subprocess

from .probe import ClipInfo
from .proxy import TONEMAP, proxy_size


def make_preview(info: ClipInfo, out_file: str, long_edge: int = 1080) -> str:
    w, h = proxy_size(info, long_edge)
    chain = ([TONEMAP] if info.hdr else []) + [f"scale={w}:{h}", "format=yuv420p"]
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", info.path, "-vf", ",".join(chain),
           "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
           "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", out_file]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"preview failed: {r.stderr[-500:]}")
    return out_file
