# Shot Tracer — Design

**Status:** Approved by Michael, 2026-12-13
**Date:** 2026-12-13
**Board card:** Tools → "Shot Tracer — Ball Flight Overlay for Video"

## Intent

Add a TV-broadcast-style shot tracer (a glowing line that follows the ball's flight) to Michael's own videos of basketball shots, golf shots and football throws. Most clips are shot on iPhone. First user: Michael alone. Later this may become something other people can use. The plan is to build it as a web app on the Mac mini first (Phase A), then move to a native iPhone app once it's proven (Phase B).

## Goals

- From the iPhone, pick a clip, trace the shot, and save a finished MP4 back to Photos.
- Works for basketball, golf and football throws.
- The tracer looks good enough to post: smooth, glowing, synced to the ball.
- Output keeps the clip's resolution, frame rate, orientation and color (no washed-out HDR).

## Non-goals (for now)

- Accounts, sharing, or hosting for other users.
- Live or real-time tracing while recording.
- Shot stats (speed, distance, carry) — maybe later.
- Multiple shots per clip in v1 (one tracer per clip). Michael confirmed 2026-12-13; an "Add another shot" button may come later.

## Anti-goals (a failure even if it "works")

- A tracer that visibly drifts off the ball or jitters.
- Exports that look worse than the original (compression, crushed HDR, wrong rotation).
- So many manual steps that tracing a clip takes longer than a minute or two.

## Constraints

- iPhone footage: HEVC, often HDR (Dolby Vision / HLG), vertical or horizontal, 30/60fps and 120/240fps slo-mo.
- Runs on the Mac mini (Apple Silicon); used from the phone over Wi-Fi or the existing Cloudflare tunnel.
- Phase B should be able to reuse the core ideas, so the tracker logic and tracer style live apart from the web UI.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A (picked)** | Web app on the Mac mini, opened from the iPhone | Fastest to try; Mac does the heavy work; needs the Mac on and a clip upload |
| B (next phase) | Native iPhone app (Swift, Apple Vision, on-device) | Best long-term product; much slower to get a first version |
| C | Mac-only tool (AirDrop clips in) | Simplest build; most friction, weakest path to a product |

Michael picked A to start, with a move to B once it's ready.

## How it works (Phase A)

**Flow on the phone**
1. Open the Shot Tracer page; pick a clip from Photos; pick the sport.
2. Scrub to the release moment and tap the ball.
3. The app tracks the ball and shows a preview of the tracer over the video.
4. Adjust if needed (drag the apex/landing point, trim start/end of the trace, pick style and color).
5. Export → download the MP4 → save to Photos.

**Tracking**
- Ball detection on each frame near the predicted position, seeded by Michael's tap.
- Where the ball is lost (blur, sky, out of frame), fill the gap with a fitted flight curve:
  - basketball and football: a projectile arc fitted to the visible points;
  - golf: a flight curve with launch, apex and landing, which Michael can drag into place, since golf balls are rarely visible for long.
- Smooth the final path so the line never jitters.
- Build order: basketball first (easiest to track), then football, then golf.

**Tracer look**
- Line draws on in sync with the ball, with a bright head and fading glow trail.
- Two styles to start: classic broadcast line and a stylized shader glow.
- A color preset per sport, overridable.

**Export**
- Render at source resolution, frame rate and orientation, keeping HDR color metadata.
- HEVC MP4 so it saves cleanly to iPhone Photos.

## Builder's calls (Claude's proposals, not yet confirmed by Michael)

- Backend: Python on the Mac mini (FastAPI) with OpenCV and ffmpeg; ball detection with a small YOLO-style model (the "sports ball" class) run through Core ML for speed.
- Frontend: one mobile web page; preview drawn in the browser on a canvas over the video (WebGL for the shader style).
- Path and style stored as plain JSON per clip, so Phase B (iPhone) can reuse the same format.
- Lives at `~/Jimmy/shot-tracer`, repo `youngJimmyG/shot-tracer`; picked up by the nightly commit.
- Port: 7790 locally (next to the existing services), HTTPS for phone use like the voice app.

## Left to the builder

- Exact model choice and tracking thresholds, tuned on Michael's real clips.
- Upload size handling for long or 4K slo-mo clips.

## Sample clips

Basketball samples are on the Mac in `samples/basketball/` (not in Git):
- `hoop-01-ground-cam-4k60-hdr.mov`: raw iPhone, 3840x2160 HEVC 10-bit HLG, rotation -90 (displays vertical), 60fps (variable), low floor camera; ball flies away from camera through bright lights and haze.
- `hoop-02-edit-shooting-machine-24fps.mov`: edited piece, 1080x1920 SDR, 24fps; ends with shooting-machine reps with several balls in frame.

Still needed: football and golf clips.
