"""Burn the tracer into the original video at full quality."""
import json
import os
import shutil
import subprocess
import tempfile
from typing import Callable

import cv2
import numpy as np

from .draw import draw_shots, shot_phase, stats_phase
from .path import ClipShots
from .probe import ClipInfo

# overlay (sRGB) → the clip's HDR color, so the tracer isn't washed out or neon
HLG_OVERLAY = ("zscale=tin=iec61966-2-1:pin=bt709:min=gbr:rin=full:"
               "t=arib-std-b67:p=bt2020:m=bt2020nc:r=tv:npl=203,format=yuva444p10le")


def frame_times(path: str) -> list[float]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "frame=pts_time", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    return [float(f["pts_time"]) for f in json.loads(out)["frames"] if "pts_time" in f]


def _has_encoder(name: str) -> bool:
    out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    return f" {name} " in out


def _encoder_args(info: ClipInfo, ten_bit: bool) -> list[str]:
    if _has_encoder("hevc_videotoolbox"):   # Apple Silicon hardware encoder
        args = ["-c:v", "hevc_videotoolbox", "-q:v", "65"]
        args += ["-profile:v", "main10", "-pix_fmt", "p010le"] if ten_bit else ["-pix_fmt", "yuv420p"]
    else:
        args = ["-c:v", "libx265", "-crf", "18", "-preset", "fast", "-x265-params", "log-level=error",
                "-pix_fmt", "yuv420p10le" if ten_bit else "yuv420p"]
    return args + ["-tag:v", "hvc1"]


def _color_args(info: ClipInfo) -> list[str]:
    args = []
    for flag, val in (("-color_trc", info.color_transfer), ("-color_primaries", info.color_primaries),
                      ("-colorspace", info.color_space)):
        if val and val != "unknown":
            args += [flag, val]
    return args


MP4_AUDIO = {"aac", "alac", "mp3", "ac3", "eac3"}


def audio_args(path: str) -> list[str]:
    """Copy the audio tracks an MP4 can hold. If there are none, convert the first one ffmpeg
    can read to AAC. Tracks it can't read (iPhone spatial audio, 'apac') are left out."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                          "stream=index,codec_name", "-of", "json", path],
                         capture_output=True, text=True).stdout
    streams = json.loads(out or "{}").get("streams", [])
    ok = [s["index"] for s in streams if s.get("codec_name") in MP4_AUDIO]
    if ok:
        args = []
        for i in ok:
            args += ["-map", f"0:{i}"]
        return args + ["-c:a", "copy"]
    readable = [s["index"] for s in streams if s.get("codec_name") not in (None, "unknown", "none")]
    if readable:
        return ["-map", f"0:{readable[0]}", "-c:a", "aac", "-b:a", "192k"]
    return []


def _write_png(img_rgba_premul: np.ndarray, file: str) -> None:
    a = img_rgba_premul[..., 3:4].astype(np.float32)
    rgb = img_rgba_premul[..., :3].astype(np.float32)
    straight = np.where(a > 0, rgb * 255.0 / np.maximum(a, 1), 0)    # overlay wants straight alpha
    out = np.dstack([np.clip(straight, 0, 255).astype(np.uint8), img_rgba_premul[..., 3]])
    cv2.imwrite(file, cv2.cvtColor(out, cv2.COLOR_RGBA2BGRA), [cv2.IMWRITE_PNG_COMPRESSION, 1])


def export(info: ClipInfo, clip: ClipShots, out_file: str,
           progress: Callable[[float], None] | None = None) -> str:
    size = (info.width, info.height)
    times = frame_times(info.path)
    tmp = tempfile.mkdtemp(prefix="shottracer-")
    try:
        # a new overlay image only while some tracer is growing or fading; otherwise the
        # previous image is held (a single entry with a longer duration)
        entries: list[tuple[str, float]] = []
        empty = os.path.join(tmp, "empty.png")
        _write_png(np.zeros((size[1], size[0], 4), np.uint8), empty)
        enabled = [e.path for e in clip.shots if e.enabled]
        stats = [e.stats for e in clip.shots if e.enabled] if clip.show_stats else []
        prev_key = None
        n = len(times)
        for i, t in enumerate(times):
            dur = (times[i + 1] - t) if i + 1 < n else max(1e-3, info.duration - t) or 1 / 30
            phases = tuple(shot_phase(p, clip.style, t) for p in enabled)
            key = phases + tuple(stats_phase(st, t) for st in stats)
            if all(k in ("before", "gone") for k in phases):
                f = empty
            elif entries and key == prev_key and not any(isinstance(k, tuple) for k in key):
                f = entries[-1][0]
            else:
                f = os.path.join(tmp, f"o{i:06d}.png")
                _write_png(draw_shots(clip, t, size), f)
            prev_key = key
            if entries and entries[-1][0] == f:
                entries[-1] = (f, entries[-1][1] + dur)
            else:
                entries.append((f, dur))
            if progress:
                progress(0.3 * (i + 1) / n)
        lst = os.path.join(tmp, "overlay.txt")
        with open(lst, "w") as fh:
            fh.write("ffconcat version 1.0\n")
            for f, d in entries:
                fh.write(f"file '{f}'\nduration {d:.6f}\n")
            fh.write(f"file '{entries[-1][0]}'\n")
        ten_bit = info.hdr or "10" in info.pix_fmt
        ov = "[1:v]format=rgba"
        if info.hdr:
            ov += f",format=gbrap,{HLG_OVERLAY}"
        ov += "[ov]"
        main_fmt = "yuv420p10" if ten_bit else "yuv420"
        fc = f"{ov};[0:v][ov]overlay=format={main_fmt}:eof_action=repeat:shortest=0[v]"
        cmd = ["ffmpeg", "-v", "error", "-y", "-nostats", "-progress", "pipe:1",
               "-i", info.path, "-f", "concat", "-safe", "0", "-i", lst,
               "-filter_complex", fc, "-map", "[v]", *audio_args(info.path),
               "-fps_mode", "passthrough", "-map_metadata", "0"]   # keeps the recording date for Photos
        cmd += _encoder_args(info, ten_bit) + _color_args(info)
        cmd += ["-movflags", "+faststart", out_file]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for line in proc.stdout:
            if progress and line.startswith("out_time_us=") and info.duration > 0:
                try:
                    progress(0.3 + 0.7 * min(1.0, int(line.split("=")[1]) / 1e6 / info.duration))
                except ValueError:
                    pass
        err = proc.stderr.read()
        if proc.wait() != 0:
            raise RuntimeError(f"export failed: {err[-800:]}")
        if progress:
            progress(1.0)
        return out_file
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
