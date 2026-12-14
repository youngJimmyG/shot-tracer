"""Synthetic test clips: an orange ball on a known parabola, with options for
rotation metadata, HDR tags, variable frame rate, distractor balls and a gap."""
import json
import subprocess
from dataclasses import dataclass, field

import cv2
import numpy as np

BALL_T0, BALL_T1 = 0.5, 2.0
ORANGE_BGR = (26, 106, 230)  # basketball orange


def truth_xy(t: float) -> tuple[float, float]:
    """Normalized display position of the ball at time t (valid BALL_T0..BALL_T1)."""
    u = (t - BALL_T0) / (BALL_T1 - BALL_T0)
    x = 0.2 + 0.6 * u
    y = 0.75 - 2.0 * u + 2.0 * u * u  # 0.75 → 0.25 apex → 0.75
    return x, y


@dataclass
class Synth:
    path: str
    truth: dict = field(default_factory=dict)

    def truth_at(self, t: float) -> tuple[float, float]:
        return truth_xy(t)


def _frame_times(path: str) -> list[float]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "frame=pts_time", "-of", "json", path],
        capture_output=True, text=True, check=True).stdout
    return [float(f["pts_time"]) for f in json.loads(out)["frames"]]


def make_clip(path, *, size=(360, 640), fps=30, duration=3.0, rotation=0,
              hdr=False, vfr=False, distractors=0, gap=None) -> dict:
    """Write an HEVC .mov. size is (width, height) in display orientation.
    rotation: degrees clockwise a player must turn the coded picture (0 or 90).
    Returns ground truth {"times", "xy", "last_pts"}."""
    w, h = size
    n = int(round(duration * fps))
    coded = (h, w) if rotation in (90, 270) else (w, h)
    cmd = ["ffmpeg", "-v", "error", "-y"]
    cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{coded[0]}x{coded[1]}",
            "-r", str(fps), "-i", "-"]
    vf = []
    if vfr:
        vf.append("setpts='(N/%d + 0.002*(2*mod(N,2)-1)*gt(N,0))/TB'" % fps)
    if hdr:  # real HLG pixels, as an iPhone would record them
        vf.append("zscale=tin=bt709:pin=bt709:min=gbr:rin=full:t=arib-std-b67:p=bt2020:m=bt2020nc:r=tv:npl=203")
    if vf:
        cmd += ["-vf", ",".join(vf)]
    if vfr:
        cmd += ["-fps_mode", "passthrough", "-video_track_timescale", "90000"]
    cmd += ["-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "log-level=error",
            "-tag:v", "hvc1"]
    if hdr:
        cmd += ["-pix_fmt", "yuv420p10le", "-color_trc", "arib-std-b67",
                "-color_primaries", "bt2020", "-colorspace", "bt2020nc"]
    else:
        cmd += ["-pix_fmt", "yuv420p"]
    out_path = str(path) + ".tmp.mov" if rotation else str(path)
    cmd += [out_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    rng = np.random.default_rng(1)
    spots = [(rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9)) for _ in range(distractors)]
    r = 10
    for i in range(n):
        t = i / fps
        img = np.full((h, w, 3), (60, 50, 45), np.uint8)
        cv2.rectangle(img, (0, int(h * 0.85)), (w, h), (120, 125, 130), -1)  # floor (neutral, not orange)
        for sx, sy in spots:
            cv2.circle(img, (int(sx * w), int(sy * h)), r, ORANGE_BGR, -1, cv2.LINE_AA)
        visible = BALL_T0 <= t <= BALL_T1 and not (gap and gap[0] <= t <= gap[1])
        if visible:
            x, y = truth_xy(t)
            cv2.circle(img, (int(round(x * w)), int(round(y * h))), r, ORANGE_BGR, -1, cv2.LINE_AA)
        if rotation == 90:  # coded picture is the display picture turned counter-clockwise
            img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed writing synthetic clip")
    if rotation:
        # tag only (stream copy); display_rotation is counter-clockwise, so -rotation
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-display_rotation", str(-rotation),
                        "-i", out_path, "-c", "copy", str(path)], check=True)
    times = _frame_times(str(path))
    vis = [t for t in times if BALL_T0 <= t <= BALL_T1 and not (gap and gap[0] <= t <= gap[1])]
    return {"times": vis, "xy": [truth_xy(t) for t in vis], "last_pts": times[-1],
            "all_times": times}
