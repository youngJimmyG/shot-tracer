"""Run the whole pipeline on a real clip and write a traced MP4 plus a contact sheet.

    python3 scripts/try_sample.py samples/basketball/hoop-01-ground-cam-4k60-hdr.mov 8.0 0.31 0.33
    (time of release in seconds, then where the ball is: x and y as 0–1 of the picture)
    add --no-export to only check the tracking
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shottracer.arc import fit_path  # noqa: E402
from shottracer.draw import draw_frame  # noqa: E402
from shottracer.probe import probe  # noqa: E402
from shottracer.proxy import iter_proxy  # noqa: E402
from shottracer.path import ClipShots, ShotEntry  # noqa: E402
from shottracer.render import export  # noqa: E402
from shottracer.track import track  # noqa: E402


def contact_sheet(info, path, obs, out_png, n=12):
    t0, t1 = path.start_t - 0.1, path.end_t + 0.2
    want = list(np.linspace(t0, t1, n))
    frames = []
    for f in iter_proxy(info, long_edge=640, t0=max(0, t0), t1=t1):
        if want and f.t >= want[0]:
            want.pop(0)
            img = f.image.copy()
            h, w = img.shape[:2]
            ov = draw_frame(path, f.t, (w, h)).astype(np.float32) / 255
            img = (ov[..., 2::-1] * 255 + img * (1 - ov[..., 3:4])).astype(np.uint8)
            for o in obs:   # detections as small green dots
                if abs(o.t - f.t) < 1e-3:
                    cv2.circle(img, (int(o.x * w), int(o.y * h)), 9, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(img, f"{f.t:.2f}s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            frames.append(img)
    while len(frames) % 6:
        frames.append(np.zeros_like(frames[0]))
    rows = [np.hstack(frames[i:i + 6]) for i in range(0, len(frames), 6)]
    sheet = np.vstack(rows)
    s = 1800 / sheet.shape[1]
    cv2.imwrite(out_png, cv2.resize(sheet, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("t", type=float)
    ap.add_argument("x", type=float)
    ap.add_argument("y", type=float)
    ap.add_argument("--no-export", action="store_true")
    a = ap.parse_args()
    info = probe(a.clip)
    print(f"{info.width}x{info.height} {info.avg_fps:.2f}fps hdr={info.hdr} rotation={info.rotation}")
    t = time.time()
    obs = track(info, a.t, (a.x, a.y))
    path = fit_path(obs, fps=info.avg_fps or 30)
    print(f"tracked {len(obs)} detections, path {path.start_t:.2f}–{path.end_t:.2f}s "
          f"({len(path.points)} points) in {time.time() - t:.1f}s")
    if not path.points:
        sys.exit("no ball found at that tap")
    os.makedirs("exports", exist_ok=True)
    name = os.path.splitext(os.path.basename(a.clip))[0]
    contact_sheet(info, path, obs, f"exports/{name}-sheet.png")
    print(f"contact sheet: exports/{name}-sheet.png")
    if not a.no_export:
        t = time.time()
        out = export(info, ClipShots([ShotEntry(path)], path.style), f"exports/{name}-traced.mp4")
        print(f"export: {out} in {time.time() - t:.1f}s")


if __name__ == "__main__":
    main()
