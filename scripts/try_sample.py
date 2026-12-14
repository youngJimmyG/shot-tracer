"""Run the automatic pipeline on a clip: find the shots, trace them, export, contact sheet.

    python3 scripts/try_sample.py samples/basketball/hoop-03-behind-shooter-3-shots-hdr.mov
    add --no-export to stop after finding and tracing the shots
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shottracer.autoshot import trace_shot  # noqa: E402
from shottracer.ball_model import scan, yolo_model  # noqa: E402
from shottracer.draw import draw_shots  # noqa: E402
from shottracer.path import ClipShots, ShotEntry, Style, save_clip_shots  # noqa: E402
from shottracer.probe import probe  # noqa: E402
from shottracer.proxy import iter_proxy  # noqa: E402
from shottracer.render import export  # noqa: E402
from shottracer.shots import link_flights, pick_shots  # noqa: E402


def contact_sheet(info, clip, out_png):
    """Per shot: release, mid-flight, at the rim, and fading."""
    tiles = []
    for e in clip.shots:
        p = e.path
        for t in (p.start_t + 0.05, (p.start_t + p.end_t) / 2, p.end_t,
                  p.end_t + clip.style.hold + clip.style.fade / 2):
            f = next(iter_proxy(info, long_edge=480, t0=max(0, t), t1=t + 0.1), None)
            if f is None:
                continue
            img = f.image.copy()
            h, w = img.shape[:2]
            ov = draw_shots(clip, f.t, (w, h)).astype(np.float32) / 255
            img = (ov[..., 2::-1] * 255 + img * (1 - ov[..., 3:4])).astype(np.uint8)
            cv2.putText(img, f"{f.t:.2f}s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            tiles.append(img)
    if not tiles:
        return
    blank = np.zeros_like(tiles[0])
    rows = [np.hstack(tiles[i:i + 4] + [blank] * (4 - len(tiles[i:i + 4]))) for i in range(0, len(tiles), 4)]
    cv2.imwrite(out_png, np.vstack(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--no-export", action="store_true")
    a = ap.parse_args()
    info = probe(a.clip)
    print(f"{info.width}x{info.height} {info.avg_fps:.2f}fps {info.duration:.1f}s hdr={info.hdr}", flush=True)
    t = time.time()
    frames = scan(info, yolo_model())
    print(f"scan: {time.time() - t:.0f}s", flush=True)
    t = time.time()
    shots = pick_shots(link_flights(frames))
    entries = [ShotEntry(p) for p in (trace_shot(info, s) for s in shots) if p.points]
    clip = ClipShots(entries, Style())
    print(f"shots: {len(entries)} " + " ".join(f"[{e.path.start_t:.2f}-{e.path.end_t:.2f}s]" for e in entries)
          + f" (traced in {time.time() - t:.0f}s)", flush=True)
    os.makedirs("exports", exist_ok=True)
    name = os.path.splitext(os.path.basename(a.clip))[0]
    save_clip_shots(clip, f"exports/{name}-shots.json")
    contact_sheet(info, clip, f"exports/{name}-sheet.png")
    if entries and not a.no_export:
        t = time.time()
        out = export(info, clip, f"exports/{name}-traced.mp4")
        print(f"export: {out} in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
