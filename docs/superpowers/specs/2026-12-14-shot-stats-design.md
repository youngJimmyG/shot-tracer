# Shot stats overlay + off-screen tracing — design

Status: approved by Michael · 2026-12-14 · revised 2026-12-14: ball-as-ruler is the main method (court lines failed on Michael's gyms)

## Why

Michael wants a car-dashboard feel layered over his shot tracer. The numbers
are meant to add to the experience of watching the clip and to help a shooter
correct future shots: a flat arc, a short jump, a release that's too slow.
The tracer also has to keep following the ball when it leaves the frame
through **any** edge, on every new clip, not only over the top.

## Goals

For each traced shot, the export (and the phone preview) shows:

| Stat | Unit | Appears at | Placed |
|---|---|---|---|
| Jump height | inches (`↑ 12″ jump`) | release | pill by the shooter's feet |
| Shot distance | feet (`24 ft`) | release | pill under the jump, by the shooter's feet |
| Launch angle | degrees (`52°`) | release | at the release point, dashed horizontal + arc mark, pill on the side away from the ball's travel |
| Release speed | mph (`21 mph`) | release | pill under the angle |
| Peak height | feet above the floor (`peak 16 ft`) | apex time | pill just above the apex; pinned to the top edge when the apex is off-frame |
| Result | `Bucket` (green) / `Miss` (grey) | when the ball reaches the rim | pill beside the rim end of the tracer |

- The stats show up **one at a time** in that order: jump, distance, angle and speed at the start of the shot (release), then peak, then the result, and fade out with that shot's tracer (same `hold`/`fade` as the tracer).
- Layout follows mockup C as Michael approved it (mockC_all.png).
- The tracer follows the ball off the left, right or top edge and back in. Its off-frame part is computed but only the on-frame part is drawn.
- There's a Stats on/off switch in the phone UI, on by default. Exports respect it.

## Non-goals

- Golf and football.
- A trained rim/hoop detector (approach C), since no trustworthy weights exist.
- Shot history across clips, shooting percentages, or coaching advice text.
- Tapping to calibrate.

## Anti-goals

- Nonsense numbers. A value outside a sane range (see "Sanity") is left out rather than shown.
- Making up a stat. If neither method can measure a stat on a shot, that pill is left out.
- A `Miss` on a shot that went in. When the app isn't sure about the result, no result pill is shown.

## Approaches considered

- **A. Ball as the ruler.** Uses ball size (9.4 in), gravity and the 10 ft rim. Works on any clip with the ball and shooter in frame, accurate to about ±2 ft / ±5°.
- **B. Court lines for scale (first chosen; failed on Michael's real gyms).** Matching the visible lines to a standard court gives the camera's position and aim, so every point becomes a real position. It's the most accurate, but it needs enough court in view.
- **C. Trained rim detector.** Not doable today because there's no labeled footage and no trusted weights.

**First chosen:** B with A as fallback. **Revised (Michael, after B failed on both of his gyms):**
A is the main and only method, and numbers show without `≈`. The gyms have non-standard
extra lines, the lane and free-throw lines are mostly hidden, and IMG_3966's hoop may be
portable (so the rim isn't at a standard court spot). The court-line code that was built
(`court.py`, `calibrate.py`) stays in the repo as groundwork for a later upgrade on
standard courts but isn't used.

## How it measures (A, ball as the ruler)

1. **3D ball path from the detector boxes.** A basketball is 9.4 in across, so its on-screen
   width tells how far it is from the camera (for a given lens focal length). Fit one 3D
   ballistic flight to the shot's detections: start point, start velocity, which way is
   "down", and the focal length, with gravity fixed at 32.17 ft/s². The fit matches the
   boxes' centers and widths.
2. **Heights.** The ball at the rim end of the tracer is at rim height, 10 ft. Peak is 10 ft
   plus how far the apex is above that point. The floor is 10 ft below the rim.
3. **Shooter.** The official Ultralytics pose model (`yolo11s-pose.pt`) finds the person whose
   feet are nearest under the ball at release, and tracks their ankles from 1 s before
   release to 0.5 s after.
4. **Stats.** Angle and speed come from the fitted velocity at release. Distance runs along
   the floor from the shooter's feet at takeoff (ankle rays meeting the floor) to the point
   under the rim. Jump is the ankles' highest rise above their standing height.
5. **Bucket / Miss.** Keep tracking the ball for 0.6 s after the tracer ends. Bucket: it drops
   straight down below the rim (at least 2 ball widths down, with little sideways drift).
   Miss: it bounces back up or off to the side. Anything else is unsure and shows no result.

## Sanity

A value is dropped (no pill) when it's outside: distance 3–45 ft, speed 8–45 mph, angle
20–75°, peak 10–30 ft, jump 0–48 in. If the 3D fit itself is poor, angle, speed, peak and
distance are all dropped.

## Off-screen tracing (any edge)

Generalize the over-the-top join to the left, right and top edges:

- When a flight exits an edge and a later flight re-enters, they're treated as one shot if the predicted ballistic path connects them in time and position.
- Arc points that fall outside the frame are kept inside the flight. Only the extension past the ends is trimmed.
- A ball that leaves the bottom edge isn't joined, because a shot doesn't do that.

## Data

- `ClipShots` goes to v3. Each `ShotEntry` gets `stats: ShotStats | None`.
- `ShotStats` holds the angle, speed, peak, jump, distance and result, each nullable. It also stores the method (`ball`), the times of release, apex and rim, and the shooter's feet point in frame coordinates.
- v2 files load with `stats=None`. Stats are computed during the scan job.

## Accuracy targets

Distance ±2 ft, peak ±2 ft, angle ±5°, speed ±2 mph, jump ±4 in.

## Acceptance checks

- A synthetic shot, rendered with a known camera and a known 3D path, reads back every stat within the targets.
- On hoop-04 (the latest clip), distance is over 23 ft and the result is Bucket.
- IMG_3966 shows 3 Buckets, with distances that agree to within 2 ft of each other.
- A synthetic shot that leaves the left or right edge and comes back is traced as one shot.
- No stat pill appears when its value is unknown.

## Calls I made (Claude) — check these

- Each shot is measured on its own, so a camera that moves between shots is fine.
- Unsure result shows no pill rather than guessing.
- Stats switch on by default; US units only.
- Jump and distance appear at the start of the shot, with angle and speed (Michael's change).
- Pose model `yolo11s-pose.pt` (small model, same family as the ball detector).

## Left to the builder

- Line detection method, template matching and RANSAC details, thresholds.
- How focal length is read from metadata.
- Pill fonts, sizes and fade curves, within the look of mockup C.
