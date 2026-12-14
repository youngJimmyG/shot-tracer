# Shot Tracer — Automatic Shots, Release-to-Rim, Dissolve

**Status:** Approved by Michael, 2026-12-13
**Builds on:** `2026-12-13-shot-tracer-design.md` and the basketball prototype (branch `basketball-prototype`)

## Intent

Michael wants every shot in a clip traced without tapping anything: each tracer starts when the ball leaves the shooter's hands, ends when the ball goes through the rim, and dissolves a few seconds later so the next shot gets a fresh tracer. Clips have at most 5 shots.

## Goals

- Upload a clip → the app finds the shots itself ("Found 3 shots").
- One tracer per shot, from release to the rim.
- Each tracer holds ~1 s after the rim, then fades out over ~1 s (adjustable). Overlapping tracers are fine.
- Michael can switch off a found shot he doesn't want; style and color apply to all shots.
- Export burns all tracers in, keeping the existing quality rules (resolution, frame rate, orientation, HDR, recording date, audio).

## Non-goals (for now)

- Finding the rim with a model or a tap (revisit only if tracers overshoot the rim).
- Tapping to add a missed shot (revisit if the scan misses shots on Michael's clips).
- Per-shot styles, golf, football.

## Anti-goals

- Passes, rebounds, dribbles, or balls parked on a rack traced as shots.
- A tracer continuing through the net or onto a different ball.
- Scanning so slow on the Mac that a 15 s clip takes minutes.

## What the test run showed (2026-12-13)

General-purpose detector (Ultralytics YOLO11s, COCO class "sports ball"), every frame at 960 px:
- **IMG_3966** (behind shooter, handheld, 720p HDR, orange shirt, orange defender dummy, rebounder passing back): 3 of 3 shots found, release to rim; passes excluded by a simple rule (long flight that rises above 35% of frame height).
- **hoop-02** (shooting machine): 4 of 4 shots found; nothing else in the air mistaken for a ball.
- **hoop-01** (ground cam, glare): ball seen in ~25% of shot frames — enough to locate the shot; the existing color tracker fills the gaps.
- Time here: ~131 s for a 15 s clip on 2 cloud CPU cores. Needs measuring on the Mac.

## Approaches

| | Approach | Trade-off |
|---|---|---|
| A | Scan for orange movement with the existing tracker | No new parts, but without a tap there's no ball color to learn; failed on wood ceiling, skin, dull balls |
| **B (picked)** | Trained ball detector finds the shots; existing tracker and arc code draw them | Robust to glare/wood/skin; adds a model and its setup; model license (AGPL-3.0) is fine for personal use but must be revisited before others use it |
| C | Color scan for candidates + model to confirm | Faster than B but more tuning and still blind where color fails |

Michael picked B.

## How it works

**1. Scan** (new): run the detector on a proxy of the whole clip (upright, SDR, long edge 960), class "sports ball", low confidence threshold (0.1). Every frame for ≤ 30 fps clips; every other frame above that (both directions of the gap get filled later).

**2. Link into flights**: chain detections frame to frame (within 0.2 s and a distance that grows with the gap). Stationary detections (a ball on a rack, a light) never form flights.

**3. Pick the shots**: a flight is a shot if it has ≥ 8 points, moves > 12% of the frame, and rises above 35% of frame height (the rim is always up there; passes and dribbles stay low). Keep up to 5, earliest first; if more qualify, keep the 5 tallest arcs.

**4. Fill each shot** with the existing tracker (color learned from the detector's own boxes instead of a tap), forward to the rim and backward to the release, using the existing stop rules (direction, step size, capped search). Then the existing local arc fit.

**5. Release and rim**:
- *Release*: the first point of the flight, extended backward by the tracker until the ball stops moving like a free flight (it merges with the shooter's hands).
- *Rim*: where the flight ends — the ball disappears into the net or bounces off (the tracker's direction/step rules stop it). No fitted extension after the last sighting (EXTEND_AFTER = 0 for shots).

**6. Dissolve**: each tracer draws on as today, holds `hold` seconds (default 1.0) after its end, then fades to nothing over `fade` seconds (default 1.0). Both are adjustable on the page.

**7. Data**: `ShotPath` stays one shot. A clip gets a `ClipShots` file: list of shots (each a `ShotPath` plus `enabled`), one shared `Style` with `hold` and `fade`. Version 2 of the saved format; reading a v1 single path still works.

**8. Page**: after upload, "Finding shots…" with progress, then "Found N shots" with a mark per shot on the scrub bar and a switch per shot; style, color, hold/fade; export. "No shots found" says so plainly and suggests checking that the ball is visible in the air.

## Constraints (carried over)

- Same export rules as the prototype; tracers never drawn outside the picture.
- Core logic stays free of the web server so the iPhone app (Phase B) can reuse it; the detector sits behind the existing `Detector`-style interface so a Core ML or different model can replace it.
- Model weights only from trusted sources (Ultralytics' official release) — no unvetted weight files.

## Builder's calls (Claude's, not confirmed by Michael)

- Model: YOLO11s COCO via `ultralytics`; on the Mac, exported to Core ML for speed if `ultralytics` export works there.
- Hold 1.0 s and fade 1.0 s defaults; fade is linear in opacity.
- Detection threshold 0.1, shot rule constants above (tuned on 3 clips).
- Scanning runs as a background job with progress, like export.

## Open / to measure

- Scan time on the Mac mini.
- Whether shots ever end short of or past the rim on new clips.
