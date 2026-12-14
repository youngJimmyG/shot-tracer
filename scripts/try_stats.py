"""Measure shot stats on a real clip and print them, with a picture per shot to check.

    python3 scripts/try_stats.py CLIP [--dets saved_detections.json]

--dets reuses detector boxes saved earlier ([{"t", "dets": [[x, y, w, conf], ...]}]) instead of
running the ball model.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shottracer.autoshot import shot_stats, snap_to_rim, trace_shot  # noqa: E402
from shottracer.ball_model import FrameDets, scan, yolo_model  # noqa: E402
from shottracer.draw import draw_shots  # noqa: E402
from shottracer.path import ClipShots, ShotEntry  # noqa: E402
from shottracer.probe import probe  # noqa: E402
from shottracer.proxy import iter_proxy  # noqa: E402
from shottracer.shooter import yolo_pose_model  # noqa: E402
from shottracer.shots import link_flights, pick_shots  # noqa: E402
from shottracer.stats import label  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--dets")
    ap.add_argument("--out", default="samples/out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    info = probe(a.clip)
    print(f"lens: {info.focal_35mm or 'unknown (using 1x main camera)'} mm")
    if a.dets:
        frames = [FrameDets(x["t"], [tuple(b) for b in x["dets"]]) for x in json.load(open(a.dets))]
    else:
        frames = scan(info, yolo_model())
    pose = yolo_pose_model()
    entries = []
    flights = pick_shots(link_flights(frames))
    paths = snap_to_rim([trace_shot(info, fl) for fl in flights])
    for i, (fl, path) in enumerate(zip(flights, paths)):
        st = shot_stats(info, fl, path, pose, frames)
        entries.append(ShotEntry(path, True, st))
        print(f"shot {i + 1} ({path.start_t:.2f}–{path.end_t:.2f}s):", label(st) if st else "no stats")
    clip = ClipShots(entries)
    tiles = []
    for e in entries:
        t = e.path.end_t + 0.2
        f = next(iter_proxy(info, long_edge=540, t0=t, t1=t + 0.1))
        img = f.image.copy()
        h, w = img.shape[:2]
        ov = draw_shots(clip, f.t, (w, h)).astype(np.float32) / 255
        tiles.append((ov[..., 2::-1] * 255 + img * (1 - ov[..., 3:4])).astype(np.uint8))
    if tiles:
        stem = os.path.splitext(os.path.basename(a.clip))[0]
        cv2.imwrite(os.path.join(a.out, f"stats_{stem}.png"), np.hstack(tiles))


if __name__ == "__main__":
    main()
