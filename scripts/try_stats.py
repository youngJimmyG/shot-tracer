"""Measure shot stats on a real clip and save pictures to check them.

    python3 scripts/try_stats.py CLIP [--dets saved_detections.json] [--calib-only]

--dets reuses detector boxes saved earlier ([{"t", "dets": [[x, y, w, conf], ...]}]) instead of
running the ball model. --calib-only stops after drawing the fitted court over each shot.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shottracer.autoshot import trace_shot  # noqa: E402
from shottracer.ball_model import FrameDets, scan, yolo_model  # noqa: E402
from shottracer.calibrate import calibrate, line_mask  # noqa: E402
from shottracer.court import COURTS  # noqa: E402
from shottracer.probe import probe  # noqa: E402
from shottracer.proxy import iter_proxy  # noqa: E402
from shottracer.shots import link_flights, pick_shots  # noqa: E402

EDGE = 960


def shot_frames(info, path, every=3):
    fr = [f.image for f in iter_proxy(info, long_edge=EDGE, t0=max(0, path.start_t - 0.5),
                                      t1=path.end_t + 0.3)]
    return fr[::every]


def focal_px(info, size):
    return None if not info.focal_35mm else info.focal_35mm / 36.0 * max(size)


def draw_court(img, cal):
    out = img.copy()
    for ln in COURTS[cal.court].lines:
        P = ln[cal.camera.depth(ln) > 1]
        if len(P) < 2:
            continue
        px = np.round(cal.camera.project(P)).astype(np.int32)
        cv2.polylines(out, [px], False, (0, 255, 255), 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--dets")
    ap.add_argument("--calib-only", action="store_true")
    ap.add_argument("--out", default="samples/out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    info = probe(a.clip)
    if a.dets:
        frames = [FrameDets(x["t"], [tuple(b) for b in x["dets"]]) for x in json.load(open(a.dets))]
    else:
        frames = scan(info, yolo_model())
    stem = os.path.splitext(os.path.basename(a.clip))[0]
    tiles = []
    for i, fl in enumerate(pick_shots(link_flights(frames))):
        path = trace_shot(info, fl)
        fr = shot_frames(info, path)
        H, W = fr[0].shape[:2]
        rim = (path.points[-1].x * W, path.points[-1].y * H)
        t0 = time.time()
        cal = calibrate(fr, rim, focal_px(info, (W, H)))
        dt = time.time() - t0
        bg = np.median(np.stack(fr), axis=0).astype(np.uint8)
        if cal is None:
            print(f"shot {i + 1}: no court found ({dt:.1f}s)")
            img = bg.copy()
            img[line_mask(bg) > 0] = (0, 0, 255)
        else:
            print(f"shot {i + 1}: {cal.court}, {cal.matched} lines, err {cal.error_px:.1f}px, "
                  f"camera at {np.round(cal.camera.center, 1)} ft, f {cal.camera.K[0, 0]:.0f}px ({dt:.1f}s)")
            img = draw_court(bg, cal)
        cv2.circle(img, (int(rim[0]), int(rim[1])), 8, (255, 0, 255), 2)
        tiles.append(cv2.resize(img, (W // 2, H // 2)))
    if tiles:
        cv2.imwrite(os.path.join(a.out, f"calib_{stem}.png"), np.hstack(tiles))


if __name__ == "__main__":
    main()
