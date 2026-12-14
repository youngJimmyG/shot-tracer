# Shot Tracer

Finds every basketball shot in an iPhone video and adds a broadcast-style tracer to each, from release to the rim (golf and football throws next).

- **Phase A (now):** web app on the Mac mini, used from the iPhone.
- **Phase B (later):** native iPhone app.

## Start it

```bash
cd ~/Jimmy/shot-tracer
./run.sh
```

First run sets up Python packages and a self-signed certificate. It prints the address to open on your phone (same Wi-Fi): `http://<mac-ip>:7790`. Needs Homebrew `ffmpeg-full` (the plain `ffmpeg` formula lacks the HDR converter iPhone clips need) and Python 3.11+.

## Use it

1. **Choose a clip** from your camera roll. It uploads, makes a preview, and **finds the shots** by itself (up to 5).
2. "Found N shots": each shot gets a tracer from the release to the rim. Tap a shot's chip to leave it out.
3. Pick **Broadcast** or **Glow**, a color, how long each tracer **Stays** after the rim and how long it **Fades**.
4. **Export video**, then **Download video**. On iPhone: open the download, tap Share, then Save Video.

Exports keep the clip's resolution, frame rate, orientation, HDR and recording date.

**Known limit:** shots are recognised by flying up toward rim height in the picture. A camera on the floor looking up (the hoop low in the frame) can miss them.

## Try it on a sample from the command line

```bash
.venv/bin/python scripts/try_sample.py samples/basketball/hoop-03-behind-shooter-3-shots-hdr.mov
```

Finds and traces the shots, prints the scan time, and writes `exports/<name>-traced.mp4` plus a contact sheet.

## Tests

```bash
.venv/bin/python -m pytest -q
```

Design: `docs/superpowers/specs/2026-12-13-shot-tracer-design.md` · Plan: `docs/superpowers/plans/2026-12-13-basketball-prototype.md`
