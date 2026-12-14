# Shot stats overlay + off-screen tracing — design

Status: approved by Michael · 2026-12-14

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

- Numbers that look exact but aren't. Anything measured with the fallback method gets a `≈` in front (`≈24 ft`).
- Making up a stat. If neither method can measure a stat on a shot, that pill is left out.
- A `Miss` on a shot that went in. When the app isn't sure about the result, no result pill is shown.

## Approaches considered

- **A. Ball as the ruler.** Uses ball size (9.4 in), gravity and the 10 ft rim. Works on any clip with the ball and shooter in frame, accurate to about ±2 ft / ±5°.
- **B. Court lines for scale (chosen).** Matching the visible lines to a standard court gives the camera's position and aim, so every point becomes a real position. It's the most accurate, but it needs enough court in view.
- **C. Trained rim detector.** Not doable today because there's no labeled footage and no trusted weights.

**Chosen:** B as the main method. **A is the fallback** on clips where the court can't be found, with every number marked `≈` (Michael's choice).

## How it measures (B)

1. **Court calibration, per shot.** Use frames around that shot's release, because the camera can move between shots (the shooting-machine edit). Find painted floor lines and fit them to a court template, picking the best match among NBA, NCAA and high-school layouts. If none matches clearly, use NBA. Use the rim end of the tracer as one more known point: the rim center sits 10 ft up, at its template spot. Get the camera focal length from the clip's metadata when the iPhone writes it, and estimate it otherwise. Accept the calibration only when enough lines match and reprojection error is below a threshold. Otherwise fall back to A.
2. **Shooter.** Run the official Ultralytics pose model (`yolo11s-pose.pt`, same licence as the ball model). Pick the person whose feet are nearest under the ball at release. Track their ankles from 1 s before release to 0.5 s after.
3. **Shot plane.** A shot flies in a near-vertical plane through the shooter's feet and the rim. Each tracer point's camera ray is intersected with that plane to get a 3D arc, which is then fit with gravity (32.17 ft/s²).
4. **Stats.** Angle and speed come from the fitted velocity at release. Peak is the arc's highest point above the floor. Distance runs along the floor from the midpoint of the shooter's feet at takeoff to the point under the rim center. Jump is the ankles' highest rise above their standing height.
5. **Bucket / Miss.** Bucket means the ball comes down through rim height within the rim's radius and keeps going below it. Miss means the ball is clearly outside the rim at rim height, or bounces back up. Anything else counts as unsure and gets no pill.

## Fallback (A)

- **Scale and depth:** px-per-foot comes from the ball's on-screen size (9.4 in), and depth comes from how that size changes. A gravity fit sets the vertical scale, and the rim sits at 10 ft.
- **Jump:** comes from the ankle rise, scaled by the ball's size at release.
- **Bucket / Miss:** decided in 2D around the tracer's rim end.
- **Labels:** every number gets a `≈` in front.

## Off-screen tracing (any edge)

Generalize the over-the-top join to the left, right and top edges:

- When a flight exits an edge and a later flight re-enters, they're treated as one shot if the predicted ballistic path connects them in time and position.
- Arc points that fall outside the frame are kept inside the flight. Only the extension past the ends is trimmed.
- A ball that leaves the bottom edge isn't joined, because a shot doesn't do that.

## Data

- `ClipShots` goes to v3. Each `ShotEntry` gets `stats: ShotStats | None`.
- `ShotStats` holds the angle, speed, peak, jump, distance and result, each nullable. It also stores the method (`court` or `ball`), the times of release, apex and rim, and the shooter's feet point in frame coordinates.
- v2 files load with `stats=None`. Stats are computed during the scan job.

## Accuracy targets

- **Court method:** distance ±1 ft, peak ±1 ft, angle ±3°, speed ±1.5 mph, jump ±3 in.
- **Fallback:** ±2 ft, ±5°, ±2 mph, ±4 in.

## Acceptance checks

- A synthetic court clip, rendered with a known camera and a known 3D shot, reads back every stat within the court targets. The same clip with its lines removed reads back within the fallback targets and shows `≈`.
- On hoop-04 (the latest clip), distance is over 23 ft and the result is Bucket.
- IMG_3966 shows 3 Buckets, with distances that agree to within 2 ft of each other.
- A synthetic shot that leaves the left or right edge and comes back is traced as one shot.
- No stat pill appears when its value is unknown.

## Calls I made (Claude) — check these

- Per-shot calibration rather than one per clip (handles moving cameras).
- Court type picked automatically, NBA when unsure.
- Unsure result shows no pill rather than guessing.
- Stats switch on by default; US units only.
- Jump and distance appear at the start of the shot, with angle and speed (Michael's change).
- Pose model `yolo11s-pose.pt` (small model, same family as the ball detector).

## Left to the builder

- Line detection method, template matching and RANSAC details, thresholds.
- How focal length is read from metadata.
- Pill fonts, sizes and fade curves, within the look of mockup C.
