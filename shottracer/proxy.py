"""Decode a small, upright, 8-bit SDR copy of a clip for tracking, with each
frame's real timestamp from the file (iPhone clips are variable frame rate)."""
import re
import subprocess
import threading
from dataclasses import dataclass
from typing import Iterator

import numpy as np

from .probe import ClipInfo

TONEMAP = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
           "tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv")
_PTS = re.compile(r"pts_time:\s*(-?[\d.]+)")


@dataclass
class ProxyFrame:
    t: float
    image: np.ndarray  # uint8 BGR, upright


def proxy_size(info: ClipInfo, long_edge: int) -> tuple[int, int]:
    s = min(1.0, long_edge / max(info.width, info.height))
    w = max(2, int(round(info.width * s / 2)) * 2)
    h = max(2, int(round(info.height * s / 2)) * 2)
    return w, h


def iter_proxy(info: ClipInfo, long_edge: int = 960, t0: float = 0.0,
               t1: float | None = None) -> Iterator[ProxyFrame]:
    w, h = proxy_size(info, long_edge)
    chain = []
    if t1 is not None:
        chain.append(f"trim=end={t1 + 1e-3:.6f}")
    if info.hdr:
        chain.append(TONEMAP)
    chain += [f"scale={w}:{h}:flags=area", "format=bgr24", "showinfo"]
    cmd = ["ffmpeg", "-v", "info", "-nostats", "-hide_banner", "-copyts"]
    if t0 > 0:
        cmd += ["-ss", f"{t0:.6f}"]
    cmd += ["-i", info.path, "-an", "-vf", ",".join(chain), "-fps_mode", "passthrough",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    pts: list[float] = []
    cond = threading.Condition()
    done = [False]

    def read_err():
        for line in iter(proc.stderr.readline, b""):
            if b"Parsed_showinfo" in line and b"pts_time" in line:
                m = _PTS.search(line.decode("utf-8", "replace"))
                if m:
                    with cond:
                        pts.append(float(m.group(1)))
                        cond.notify_all()
        with cond:
            done[0] = True
            cond.notify_all()

    th = threading.Thread(target=read_err, daemon=True)
    th.start()
    size = w * h * 3
    k = 0
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            with cond:
                cond.wait_for(lambda: len(pts) > k or done[0])
                if len(pts) <= k:
                    break
                t = pts[k]
            k += 1
            if t < t0 - 1e-3:
                continue
            yield ProxyFrame(t, np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy())
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()
        th.join(timeout=2)
