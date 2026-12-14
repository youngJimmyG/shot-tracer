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
3. Pick **Broadcast** or **Glow**, a color, how long each tracer **Stays** after the rim and how long it **Fades**. **Stats** turns the shot numbers on or off.
4. **Export video**, then **Download video**. On iPhone: open the download, tap Share, then Save Video.

Exports keep the clip's resolution, frame rate, orientation, HDR and recording date.

**Known limit:** shots are recognised by flying up toward rim height in the picture. A camera on the floor looking up (the hoop low in the frame) can miss them.

## Shot stats

Each shot gets dashboard-style numbers that appear one at a time:

| When | Where | What |
|---|---|---|
| Release | beside your feet | jump height (`↑ 12″ jump`), shot distance (`24 ft`) |
| Release | at the release point | launch angle (`52°`), ball speed (`21 mph`) |
| Top of the arc | above it (top edge if it's out of frame) | peak height (`peak 16 ft`) |
| At the rim | beside the rim | `Bucket` (green) or `Miss` (grey) |

They fade out with the tracer. A number that can't be measured, or comes out unbelievable, is simply left off.

**How it measures.** The ball is the ruler: it's 9.4 in across, so its size in the picture tells how far it is from the camera. The iPhone records which lens it used, which turns that into feet. Gravity and the 10 ft rim give heights. The shooter's ankles come from a body-pose model (`yolo11s-pose.pt`, Ultralytics' official weights, downloaded by `run.sh`). After the rim, the ball dropping straight down through the net means Bucket, and bouncing up or off to the side means Miss. If it's unclear, no result is shown.

**Accuracy (aim):** distance and peak ±2 ft, angle ±5°, speed ±2 mph, jump ±4 in. Scale set from two of Michael's shots with known distances (they agree to about ±1.5 ft). Rougher on edited clips (zoom unknown) and from a phone that moves during the shot. From behind the shooter, a front-rim miss that drops straight down can read as a Bucket.

```bash
.venv/bin/python scripts/try_stats.py samples/basketball/hoop-03-behind-shooter-3-shots-hdr.mov
```

prints each shot's stats and saves a picture per shot in `samples/out/`.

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
