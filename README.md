# Shot Tracer

Adds a broadcast-style shot tracer to iPhone videos of basketball shots (golf and football throws next).

- **Phase A (now):** web app on the Mac mini, used from the iPhone.
- **Phase B (later):** native iPhone app.

## Start it

```bash
cd ~/Jimmy/shot-tracer
./run.sh
```

First run sets up Python packages and a self-signed certificate. It prints the address to open on your phone (same Wi-Fi): `http://<mac-ip>:7790`. Needs Homebrew `ffmpeg` and Python 3.11+.

## Use it

1. **Choose a clip** from your camera roll. It uploads and makes a quick preview.
2. Scrub (or step frame by frame with ‹ ›) to the moment the ball leaves your hands and **tap the ball**.
3. The tracer appears. Pick **Broadcast** or **Glow**, a color, and trim where it **Starts** and **Ends**.
4. **Export video**, then **Download video**. On iPhone: open the download, tap Share, then Save Video.

Exports keep the clip's resolution, frame rate, orientation and HDR. One shot per clip for now.

## Try it on a sample from the command line

```bash
.venv/bin/python scripts/try_sample.py samples/basketball/hoop-01-ground-cam-4k60-hdr.mov 8.0 0.31 0.33
```

Arguments: the clip, the release time in seconds, and where the ball is (x and y as 0–1 of the picture). Writes `exports/<name>-traced.mp4` and a contact sheet.

## Tests

```bash
.venv/bin/python -m pytest -q
```

Design: `docs/superpowers/specs/2026-12-13-shot-tracer-design.md` · Plan: `docs/superpowers/plans/2026-12-13-basketball-prototype.md`
