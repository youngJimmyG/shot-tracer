"""Draw a shot's stats as small pills on the picture, like a car's dashboard.

Jump and distance sit by the shooter's feet, angle and speed at the release, the peak above
the top of the arc, and Bucket/Miss beside the rim. Each one appears when that moment comes
and they all fade out with the tracer.
"""
import math
from dataclasses import dataclass

import cairocffi as cairo
import numpy as np

from .path import ShotPath, ShotStats, Style

APPEAR = 0.15                       # s for a pill to fade in
TEXT = 0.03                         # text size, share of the frame width
PILL_RGBA = (0.04, 0.05, 0.06, 0.72)
BUCKET_RGB = (31, 158, 84)          # #1f9e54
MISS_RGB = (107, 112, 118)          # #6b7076
FONT = "DejaVu Sans"


@dataclass
class Pill:
    text: str
    box: tuple[float, float, float, float]     # x, y, w, h in px
    appear_t: float
    bg: tuple[float, float, float, float] = PILL_RGBA
    bold: bool = False


def _point_at(path: ShotPath, t: float) -> tuple[float, float]:
    pts = path.points
    if t <= pts[0].t:
        return pts[0].x, pts[0].y
    for a, b in zip(pts, pts[1:]):
        if a.t <= t <= b.t:
            u = (t - a.t) / (b.t - a.t) if b.t > a.t else 0
            return a.x + u * (b.x - a.x), a.y + u * (b.y - a.y)
    return pts[-1].x, pts[-1].y


def _measure(text: str, size_px: float, bold: bool) -> tuple[float, float]:
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, 1, 1)
    ctx = cairo.Context(surf)
    ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL,
                         cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size_px)
    adv = ctx.text_extents(text)[4]
    return adv + size_px * 0.95, size_px * 1.65


def _inside(x, y, w, h, W, H):
    return min(max(0.0, x), W - w), min(max(0.0, y), H - h)


def stat_layout(path: ShotPath, stats: ShotStats, style: Style, size: tuple[int, int]) -> dict[str, Pill]:
    """Where each known stat's pill goes and when it appears."""
    from .stats import label
    W, H = size
    if not path.points:
        return {}
    texts = label(stats)
    fs = TEXT * W
    gap = fs * 0.35
    out: dict[str, Pill] = {}

    def put(key, x, y, at, **kw):
        if key not in texts:
            return
        w, h = _measure(texts[key], fs, kw.get("bold", False))
        x, y = _inside(x(w) if callable(x) else x, y, w, h, W, H)
        out[key] = Pill(texts[key], (x, y, w, h), at, **kw)

    # release: angle + speed beside the release point, on the side away from where the ball goes
    rx, ry = path.points[0].x * W, path.points[0].y * H
    k = min(4, len(path.points) - 1)
    going_right = path.points[k].x >= path.points[0].x
    side = (lambda w: rx - fs * 1.2 - w) if going_right else (lambda w: rx + fs * 1.2)
    put("angle", side, ry - fs * 2.6, stats.release_t)
    put("speed", side, ry + gap, stats.release_t)
    # feet: jump over distance, right beside the feet (the other side if there's no room)
    if stats.feet is not None:
        fx, fy = stats.feet[0] * W, stats.feet[1] * H
        hj = _measure("Ag", fs, False)[1]
        widest = max((_measure(texts[k], fs, False)[0] for k in ("jump", "dist") if k in texts), default=0)
        right = fx + fs * 1.6 + widest <= W
        at_x = (lambda w: fx + fs * 1.6) if right else (lambda w: fx - fs * 1.6 - w)
        put("jump", at_x, fy - hj - gap / 2, stats.release_t)
        put("dist", at_x, fy + gap / 2, stats.release_t)
    # apex: above the top of the arc, pinned to the top edge when the top is out of the frame
    ax, ay = _point_at(path, stats.apex_t)
    put("peak", lambda w: ax * W - w / 2, ay * H - fs * 2.8, stats.apex_t)
    # rim: beside the end of the tracer, on the side the ball came from
    ex, ey = path.points[-1].x * W, path.points[-1].y * H
    came_from_right = path.points[0].x >= path.points[-1].x
    if "result" in texts:
        bg = BUCKET_RGB if stats.result == "bucket" else MISS_RGB
        put("result", (lambda w: ex + fs * 1.0) if came_from_right else (lambda w: ex - fs * 1.0 - w),
            ey - fs * 0.8, stats.rim_t, bg=(bg[0] / 255, bg[1] / 255, bg[2] / 255, 0.95), bold=True)
    return out


def _round_rect(ctx, x, y, w, h, r):
    ctx.new_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def draw_stats(path: ShotPath, stats: ShotStats | None, style: Style, t: float,
               size: tuple[int, int]) -> np.ndarray:
    """RGBA (premultiplied) uint8 image with the pills showing at time t."""
    from .draw import tracer_opacity
    W, H = size
    blank = np.zeros((H, W, 4), np.uint8)
    if stats is None or not path.points:
        return blank
    fade = tracer_opacity(path if path.style == style else _with_style(path, style), t)
    lay = stat_layout(path, stats, style, size)
    shown = [(k, p, min(1.0, (t - p.appear_t) / APPEAR)) for k, p in lay.items() if t >= p.appear_t]
    if fade <= 0 or not shown:
        return blank
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    fs = TEXT * W
    for key, p, a in shown:
        a *= fade
        x, y, w, h = p.box
        if key == "angle":                     # the dashed level line and the angle's arc
            _angle_mark(ctx, path, stats, size, a)
        ctx.set_source_rgba(p.bg[0], p.bg[1], p.bg[2], p.bg[3] * a)
        _round_rect(ctx, x, y, w, h, h / 2 if p.bold else h * 0.25)
        ctx.fill()
        ctx.select_font_face(FONT, cairo.FONT_SLANT_NORMAL,
                             cairo.FONT_WEIGHT_BOLD if p.bold else cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(fs)
        ctx.set_source_rgba(1, 1, 1, a)
        ctx.move_to(x + fs * 0.47, y + h - fs * 0.5)
        ctx.show_text(p.text)
    buf = np.ndarray((H, W, 4), np.uint8, surf.get_data()).copy()     # BGRA premultiplied
    return buf[..., [2, 1, 0, 3]].copy()


def _angle_mark(ctx, path: ShotPath, stats: ShotStats, size, a: float):
    W, H = size
    if stats.angle_deg is None:
        return
    rx, ry = path.points[0].x * W, path.points[0].y * H
    k = min(4, len(path.points) - 1)
    sgn = 1 if path.points[k].x >= path.points[0].x else -1
    r = 0.055 * W
    ang = math.radians(stats.angle_deg)
    ctx.set_source_rgba(1, 1, 1, 0.75 * a)
    ctx.set_line_width(max(1.0, W * 0.0028))
    ctx.set_dash([W * 0.009, W * 0.007])
    ctx.move_to(rx, ry)
    ctx.line_to(rx + sgn * r * 1.5, ry)
    ctx.stroke()
    ctx.set_dash([])
    ctx.set_line_width(max(1.0, W * 0.0037))
    ctx.new_path()
    if sgn > 0:
        ctx.arc_negative(rx, ry, r, 0, -ang)
    else:
        ctx.arc(rx, ry, r, math.pi, math.pi + ang)
    ctx.stroke()


def _with_style(path: ShotPath, style: Style) -> ShotPath:
    import dataclasses
    return dataclasses.replace(path, style=style)
