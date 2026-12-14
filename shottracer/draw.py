"""Draw the tracer for one moment in time onto a transparent canvas."""
import cairocffi as cairo
import cv2
import numpy as np

import dataclasses

from .path import ClipShots, ShotPath

FADE_PORTION = 0.4   # oldest part of the line that fades out
FADE_MIN = 0.25      # opacity at the very start of the line


def _rgb(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def visible_polyline(path: ShotPath, t: float) -> list[tuple[float, float]]:
    """Normalized points of the line as drawn at time t, ending at the ball."""
    pts = path.points
    if not pts or t < path.start_t:
        return []
    out = [(q.x, q.y) for q in pts if q.t <= t]
    nxt = next((q for q in pts if q.t > t), None)
    if out and nxt is not None:
        prev = next(q for q in reversed(pts) if q.t <= t)
        u = (t - prev.t) / (nxt.t - prev.t)
        out.append((prev.x + u * (nxt.x - prev.x), prev.y + u * (nxt.y - prev.y)))
    return out


def _stroke(size, poly, width, rgb, fade=True, scale=1.0):
    w, h = int(size[0] * scale), int(size[1] * scale)
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    ctx = cairo.Context(surf)
    ctx.set_operator(cairo.OPERATOR_SOURCE)   # overlapping joints don't double up
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.set_line_width(max(1.0, width * scale))
    n = len(poly)
    for i in range(n - 1):
        u = i / max(1, n - 2)
        a = FADE_MIN + (1 - FADE_MIN) * min(1.0, u / FADE_PORTION) if fade else 1.0
        ctx.set_source_rgba(*rgb, a)
        ctx.move_to(poly[i][0] * w, poly[i][1] * h)
        ctx.line_to(poly[i + 1][0] * w, poly[i + 1][1] * h)
        ctx.stroke()
    buf = np.ndarray((h, w, 4), np.uint8, surf.get_data()).copy()   # BGRA premultiplied
    return buf


def tracer_opacity(path: ShotPath, t: float) -> float:
    """1 until end + hold, then fading linearly to 0 over `fade` seconds."""
    since = t - (path.end_t + path.style.hold)
    if since <= 0:
        return 1.0
    if path.style.fade <= 0 or since >= path.style.fade:
        return 0.0
    return 1.0 - since / path.style.fade


def draw_frame(path: ShotPath, t: float, size: tuple[int, int]) -> np.ndarray:
    """RGBA (premultiplied) uint8 image of size (width, height) with the tracer at time t."""
    W, H = size
    opacity = tracer_opacity(path, t)
    poly = visible_polyline(path, t)
    if len(poly) < 2 or opacity <= 0:
        return np.zeros((H, W, 4), np.uint8)
    st = path.style
    rgb = _rgb(st.color)
    lw = st.width * W
    core = _stroke(size, poly, lw, rgb)
    hot = _stroke(size, poly, lw * 0.35, (1.0, 1.0, 1.0))           # white-hot center
    glow_k = 3.0 if st.name == "glow" else 1.6
    q = 0.25
    halo = _stroke(size, poly, lw * glow_k * 2, rgb, scale=q)
    k = int(max(3, lw * glow_k * q)) | 1
    halo = cv2.GaussianBlur(halo, (k * 2 + 1, k * 2 + 1), 0)
    halo = cv2.resize(halo, (W, H), interpolation=cv2.INTER_LINEAR)
    halo = (halo.astype(np.float32) * (0.9 if st.name == "glow" else 0.5))
    out = halo + core.astype(np.float32)
    out = out + hot.astype(np.float32) * 0.8
    if t < path.end_t:   # bright head on the ball while it's in flight
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
        ctx = cairo.Context(surf)
        ctx.set_source_rgba(1, 1, 1, 0.9)
        ctx.arc(poly[-1][0] * W, poly[-1][1] * H, lw * 0.9, 0, 2 * np.pi)
        ctx.fill()
        out += np.ndarray((H, W, 4), np.uint8, surf.get_data()).astype(np.float32)
    out = (np.clip(out, 0, 255) * opacity).astype(np.uint8)
    out[..., :3] = np.minimum(out[..., :3], out[..., 3:4])   # keep valid premultiplied
    return out[..., [2, 1, 0, 3]].copy()                       # BGRA → RGBA


def draw_shots(clip: ClipShots, t: float, size: tuple[int, int]) -> np.ndarray:
    """Every enabled shot's tracer at time t, in the clip's style, later shots on top, with
    each shot's stats over its own tracer when the stats switch is on."""
    from .stats_draw import draw_stats
    W, H = size
    out = np.zeros((H, W, 4), np.float32)
    for e in clip.shots:
        if not e.enabled:
            continue
        p = dataclasses.replace(e.path, style=clip.style)
        layers = [draw_frame(p, t, size)]
        if clip.show_stats and e.stats is not None:
            layers.append(draw_stats(p, e.stats, clip.style, t, size))
        for img in layers:
            if img[..., 3].max() == 0:
                continue
            img = img.astype(np.float32)
            out = img + out * (1.0 - img[..., 3:4] / 255.0)    # premultiplied "over"
    return np.clip(out, 0, 255).astype(np.uint8)


def stats_phase(stats, t: float):
    """Like shot_phase, for a shot's pills: changing while one fades in, else how many show."""
    if stats is None:
        return 0
    from .stats_draw import APPEAR
    times = [stats.release_t, stats.apex_t, stats.rim_t]
    if any(a <= t < a + APPEAR for a in times):
        return ("appearing", t)
    return sum(1 for a in times if t >= a)


def shot_phase(path: ShotPath, style, t: float):
    """What a tracer is doing at t: a constant label while it looks the same, or a
    (label, t) pair while it is changing. Lets export reuse unchanged overlay frames."""
    if not path.points or t < path.start_t:
        return "before"
    if t <= path.end_t:
        return ("growing", t)
    if t <= path.end_t + style.hold:
        return "holding"
    if t <= path.end_t + style.hold + style.fade:
        return ("fading", t)
    return "gone"
