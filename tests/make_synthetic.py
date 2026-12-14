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
              hdr=False, vfr=False, distractors=0, gap=None, wood=False, seams=False, pass_back=False, late_ball=False) -> dict:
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
        if wood:  # warm brown band, same hue family as the ball, darker (like a wood ceiling)
            cv2.rectangle(img, (0, int(h * 0.2)), (w, int(h * 0.45)), (40, 75, 130), -1)
            for k in range(0, w, 14):
                cv2.line(img, (k, int(h * 0.2)), (k + 40, int(h * 0.45)), (30, 60, 105), 3)
        for sx, sy in spots:
            cv2.circle(img, (int(sx * w), int(sy * h)), r, ORANGE_BGR, -1, cv2.LINE_AA)
        visible = BALL_T0 <= t <= BALL_T1 and not (gap and gap[0] <= t <= gap[1])
        if visible:
            x, y = truth_xy(t)
            cx, cy = int(round(x * w)), int(round(y * h))
            if seams:  # dull indoor ball, split into pieces by dark seams (like gym footage)
                cv2.circle(img, (cx, cy), r + 3, (70, 100, 150), -1, cv2.LINE_AA)
                cv2.line(img, (cx - r - 3, cy), (cx + r + 3, cy), (25, 25, 30), 3)
                cv2.line(img, (cx, cy - r - 3), (cx, cy + r + 3), (25, 25, 30), 3)
            else:
                cv2.circle(img, (cx, cy), r, ORANGE_BGR, -1, cv2.LINE_AA)
        if pass_back and BALL_T1 < t <= BALL_T1 + 0.8:  # right after, a ball heads back the other way
            u = (t - BALL_T1) / 0.8
            bx, by = 0.8 - 0.5 * u, 0.77 - 0.15 * u
            cv2.circle(img, (int(bx * w), int(by * h)), r, ORANGE_BGR, -1, cv2.LINE_AA)
        if late_ball and BALL_T1 + 0.5 <= t <= BALL_T1 + 0.9:  # another ball, far away, much later
            u = (t - BALL_T1 - 0.5) / 0.4
            cv2.circle(img, (int((0.85 + 0.05 * u) * w), int((0.6 + 0.1 * u) * h)), r, ORANGE_BGR, -1, cv2.LINE_AA)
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


# ---------------------------------------------------------------- synthetic court clips
from dataclasses import dataclass as _dc, field as _field  # noqa: E402

from shottracer.court import COURTS, RIM, Camera  # noqa: E402

G_FT = 32.17
WOOD_BGR = (120, 170, 215)
LINE_BGR = (60, 40, 30)          # dark painted lines, like the real gyms
WALL_BGR = (70, 60, 55)


@_dc
class Shot3D:
    feet: tuple[float, float]           # court ft
    release_t: float
    angle_deg: float = 50.0
    release_h: float = 8.0              # ball height at release, ft (includes the jump)
    jump_in: float = 12.0
    bucket: bool = True

    def __post_init__(self):
        fx, fy = self.feet
        d = np.array([RIM[0] - fx, RIM[1] - fy])
        self.dist = float(np.linalg.norm(d))
        self.u = d / self.dist
        self.rel_xy = np.array([fx, fy]) + 0.5 * self.u            # ball leaves just in front of the body
        D = float(np.linalg.norm(np.array(RIM[:2]) - self.rel_xy))
        th = np.radians(self.angle_deg)
        dz = RIM[2] - self.release_h
        target = D if self.bucket else D - 1.6                      # a miss comes up short: front rim
        self.v = float(np.sqrt(G_FT * target ** 2 / (2 * np.cos(th) ** 2 * (target * np.tan(th) - dz))))
        self.T = target / (self.v * np.cos(th))                      # release → rim height on the way down
        self.rim_t = self.release_t + self.T
        vz = self.v * np.sin(th)
        self.apex_t = self.release_t + vz / G_FT
        self.peak = self.release_h + vz ** 2 / (2 * G_FT)
        self.speed_mph = self.v * 3600 / 5280

    def ball(self, t: float):
        """3D ball center, or None before it's in the hands."""
        th = np.radians(self.angle_deg)
        if t < self.release_t - 0.5:
            return None
        if t < self.release_t:                                       # rising in the hands
            k = (t - (self.release_t - 0.5)) / 0.5
            z = 4.5 + k * (self.release_h - 4.5)
            xy = np.array(self.feet) + 0.5 * self.u * k
            return np.array([xy[0], xy[1], z])
        s = t - self.release_t
        if s <= self.T or not self.bucket:
            if not self.bucket and s > self.T:                       # hits the front rim, bounces up and back
                b = s - self.T
                xy = self.rel_xy + self.u * (self.v * np.cos(th) * self.T - 4.0 * b)
                return np.array([xy[0], xy[1], RIM[2] + 10.0 * b - 0.5 * G_FT * b * b])
            xy = self.rel_xy + self.u * self.v * np.cos(th) * s
            return np.array([xy[0], xy[1], self.release_h + self.v * np.sin(th) * s - 0.5 * G_FT * s * s])
        b = s - self.T                                               # through the net, slowed, then falls
        z = RIM[2] - 2.0 * b if b < 0.4 else RIM[2] - 0.8 - (b - 0.4) * 6 - 0.5 * G_FT * (b - 0.4) ** 2
        return np.array([RIM[0], RIM[1], max(0.4, z)])

    def lift(self, t: float) -> float:
        """How high the feet are off the floor, ft: up over 0.35 s to release, back down after."""
        j = self.jump_in / 12
        s = t - self.release_t
        if -0.35 <= s <= 0:
            return j * np.sin((s + 0.35) / 0.35 * np.pi / 2)
        if 0 < s <= 0.35:
            return j * np.cos(s / 0.35 * np.pi / 2)
        return 0.0

    def ankles(self, t: float):
        """Left and right ankle points, court ft."""
        side = np.array([-self.u[1], self.u[0]]) * 0.45
        z = self.lift(t) + 0.25
        a = np.array(self.feet)
        return np.array([*(a + side), z]), np.array([*(a - side), z])


@_dc
class CourtTruth:
    cameras: list                       # [(t_from, Camera)]
    shots: list
    size: tuple[int, int]
    times: list = _field(default_factory=list)

    def camera_at(self, t: float) -> Camera:
        cam = self.cameras[0][1]
        for t0, c in self.cameras:
            if t >= t0:
                cam = c
        return cam

    def shot_at(self, t: float):
        return min(self.shots, key=lambda s: abs(s.release_t + 0.5 * s.T - t))

    def ankles_px(self, t: float):
        cam, s = self.camera_at(t), self.shot_at(t)
        return [cam.project(a)[0] for a in s.ankles(t)]


def _floor_mask(cam: Camera, size):
    W, H = size
    ys, xs = np.mgrid[0:H, 0:W]
    o, d = cam.ray(np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5], 1).astype(float))
    s = -o[2] / np.where(d[:, 2] < -1e-9, d[:, 2], -1e-9)
    floor = (d[:, 2] < -1e-6) & (s < 160)
    P = o + s[:, None] * d
    return floor.reshape(H, W), P[:, 1].reshape(H, W)


def _poly(img, cam, P, color, thick_ft):
    dep = cam.depth(P)
    ok = dep > 1.0
    if ok.sum() < 2:
        return
    px = cam.project(P)
    f = cam.K[0, 0]
    for a in range(len(P) - 1):
        if ok[a] and ok[a + 1]:
            th = max(1, int(round(f * thick_ft / dep[a])))
            p0 = tuple(int(round(v * 4)) for v in px[a])
            p1 = tuple(int(round(v * 4)) for v in px[a + 1])
            cv2.line(img, p0, p1, color, th, cv2.LINE_AA, shift=2)


def _background(cam: Camera, size, court="nba", lines=True):
    W, H = size
    img = np.full((H, W, 3), WALL_BGR, np.uint8)
    mask, py = _floor_mask(cam, size)
    wood = np.array(WOOD_BGR, np.float32) * (1 + 0.04 * np.sin(py * 2.0))[..., None]   # faint planks
    img[mask] = np.clip(wood[mask], 0, 255).astype(np.uint8)
    if lines:
        for ln in COURTS[court].lines:
            _poly(img, cam, ln, LINE_BGR, 2 / 12)
    # pole, backboard, rim
    _poly(img, cam, np.array([[0, -2.0, 0], [0, -2.0, 9.5], [0, 4.0, 9.5]]), (90, 90, 95), 0.35)
    bb = np.array([[-3, 4, 9], [3, 4, 9], [3, 4, 12.5], [-3, 4, 12.5], [-3, 4, 9]], float)
    pts = cam.project(bb)
    cv2.fillPoly(img, [np.round(pts).astype(np.int32)], (235, 235, 235), cv2.LINE_AA)
    cv2.polylines(img, [np.round(pts).astype(np.int32)], True, (40, 40, 40), 2, cv2.LINE_AA)
    a = np.linspace(0, 2 * np.pi, 40)
    rim = np.stack([RIM[0] + 0.75 * np.cos(a), RIM[1] + 0.75 * np.sin(a), np.full(40, RIM[2])], 1)
    _poly(img, cam, rim, (30, 40, 170), 0.06)
    return img


def make_court_clip(path, shots, cameras, *, court="nba", lines=True, size=(540, 960), fps=30,
                    duration=None, focal_tag=None) -> CourtTruth:
    """A gym clip from a known camera: court lines, basket, a stick-figure shooter, and the ball
    on a real 3D shot. cameras: [(t_from, Camera)], so the phone can move between shots."""
    W, H = size
    duration = duration or max(s.rim_t for s in shots) + 1.0
    n = int(round(duration * fps))
    truth = CourtTruth(cameras, shots, size)
    bgs = {id(c): _background(c, size, court, lines) for _, c in cameras}
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
           "-pix_fmt", "yuv420p"]
    if focal_tag is not None:
        cmd += ["-movflags", "use_metadata_tags",
                "-metadata", f"com.apple.quicktime.camera.focal_length.35mm_equivalent={focal_tag}"]
    proc = subprocess.Popen(cmd + [str(path)], stdin=subprocess.PIPE)
    for i in range(n):
        t = i / fps
        cam = truth.camera_at(t)
        img = bgs[id(cam)].copy()
        s = truth.shot_at(t)
        la, ra = s.ankles(t)
        lift = s.lift(t)
        hip = np.array([*s.feet, 3.2 + lift])
        neck = np.array([*s.feet, 5.4 + lift])
        for a in (la, ra):
            _poly(img, cam, np.array([a, hip]), (90, 60, 40), 0.45)
        _poly(img, cam, np.array([hip, neck]), (90, 60, 40), 1.1)
        head = cam.project(np.array([[*s.feet, 5.9 + lift]]))[0]
        cv2.circle(img, tuple(int(v) for v in head), max(2, int(cam.K[0, 0] * 0.4 / cam.depth(neck)[0])),
                   (60, 70, 80), -1, cv2.LINE_AA)
        for sh in shots:
            b = sh.ball(t)
            if b is None or cam.depth(b)[0] < 1:
                continue
            c = cam.project(b)[0]
            r = max(2, int(round(cam.K[0, 0] * (4.7 / 12) / cam.depth(b)[0])))
            if -r < c[0] < W + r and -r < c[1] < H + r:
                cv2.circle(img, (int(round(c[0])), int(round(c[1]))), r, ORANGE_BGR, -1, cv2.LINE_AA)
        proc.stdin.write(img.tobytes())
        truth.times.append(t)
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed writing court clip")
    return truth


def behind_shooter_camera(size=(540, 960), eye=(9.0, 40.0, 5.0), f_frac=0.75):
    return Camera.look_at(eye=eye, target=(0.0, 9.0, 6.0), f_px=f_frac * max(size), size=size)
