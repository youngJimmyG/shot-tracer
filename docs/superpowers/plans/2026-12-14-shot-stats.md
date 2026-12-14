# Shot Stats Overlay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every traced shot gets dashboard stats (jump, distance, launch angle, speed, peak, Bucket/Miss) drawn one at a time on the export and preview, measured from the court lines with a ball-size fallback, and the tracer follows the ball off any side edge.

**Architecture:** New modules next to the existing pipeline. `court.py` holds the court templates and the camera math. `calibrate.py` finds floor lines and solves the camera. `shooter.py` finds the shooter's ankles with a pose model. `stats.py` turns the path, camera and ankles into numbers, using the ball-size method when calibration fails. `stats_draw.py` draws the pills. The scan job computes the stats once and stores them in `shots.json` (v3). Export and preview only draw them.

**Tech Stack:** Python 3, numpy, OpenCV, cairocffi, Ultralytics YOLO11 (`yolo11s.pt` for the ball, `yolo11s-pose.pt` for the body), FastAPI, plain JS canvas.

**Spec:** `docs/superpowers/specs/2026-12-14-shot-stats-design.md`

## Global Constraints

- Units: feet, inches, mph, degrees. Labels: `↑ 12″ jump`, `24 ft`, `52°`, `21 mph`, `peak 16 ft`, `Bucket`, `Miss`.
- Fallback numbers are prefixed `≈` (e.g. `≈24 ft`). An unknown value means no pill at all.
- Order of appearance: jump + distance + angle + speed at release (path.start_t), peak at apex time, result at rim time (path.end_t). Everything fades with the tracer (`tracer_opacity`).
- Ball diameter 9.4 in. Gravity 32.17 ft/s². Rim 10 ft high, 18 in across (radius 0.75 ft). Rim center 63 in (5.25 ft) from the baseline, centered across the 50 ft court width.
- Court templates (feet). Free-throw line 19 ft from baseline for all. Lane width NBA 16, NCAA 12, HS 12. 3-pt arc radius from rim center NBA 23.75 (corners 22 ft, straight to 14 ft from baseline), NCAA 22.146 (corners 21.65, straight to 9.865 ft), HS 19.75 (no corner straight). If unsure, use NBA.
- Accuracy targets: court method distance ±1 ft, peak ±1 ft, angle ±3°, speed ±1.5 mph, jump ±3 in. Fallback ±2 ft, ±5°, ±2 mph, ±4 in.
- Only official Ultralytics weights get loaded. Nothing else downloaded at runtime.
- Unsure result means no result pill. A Miss is shown only when the ball is clearly outside the rim.
- Stats switch on by default (`ClipShots.show_stats = True`).
- No subagents (Michael hasn't asked). Final review is a self-review.

## Review Focus

1. **Camera moves between shots** (shooting-machine edit). Each shot calibrates on its own frames, and one shot's camera must never be reused for another. Test in Task 8.
2. **No person found at release.** The ball method still gives angle, speed and peak, while jump and distance are omitted, and nothing crashes. Test in Task 7.
3. **Two people in frame** (rebounder under the rim). The shooter is the person whose feet are nearest below the ball at release. Test in Task 6.
4. **A bad calibration that "fits"** but gives nonsense, e.g. the rim comes out at 6 ft or the shot at 70 ft. A sanity gate (rim height 10 ± 1.5 ft from the fitted arc's end, distance 3–45 ft) falls back to the ball method. Test in Task 7.
5. **Old v2 `shots.json`** from earlier scans. It loads with `stats=None` and exports exactly as before. Test in Task 2.

---

### Task 1: Off-screen tracing on any side edge

**Files:**
- Modify: `shottracer/shots.py`
- Test: `tests/test_shots.py`

**Interfaces:**
- Produces: `join_off_screen(flights: list[Flight]) -> list[Flight]`, which replaces `join_over_top` (keep `join_over_top = join_off_screen` as an alias). `pick_shots` calls it. Constants: `EDGE = 0.08` (replaces TOP_EDGE), `OFF_SCREEN_MAX = 1.5`, `JOIN_TOL = 0.12` (fraction of frame, max miss between the ballistic prediction and the re-entry point).

- [ ] **Step 1: Write the failing tests**

```python
def _arc(t0, t1, x0, vx, y0, vy, g=1.6, dt=1/30):
    pts, t = [], t0
    while t <= t1 + 1e-9:
        u = t - t0
        pts.append((t, x0 + vx * u, y0 + vy * u + 0.5 * g * u * u, 0.02))
        t += dt
    return pts

def test_ball_leaving_the_left_edge_and_returning_is_one_shot():
    full = _arc(0.0, 1.4, 0.30, -0.45, 0.80, -1.6)            # dips past x=0 around 0.45–0.9 s
    inside = [p for p in full if 0.0 < p[1] < 1.0 and 0.0 < p[2] < 1.0]
    a = Flight([p for p in inside if p[0] < 0.5]); b = Flight([p for p in inside if p[0] > 0.5])
    out = join_off_screen([a, b])
    assert len(out) == 1 and len(out[0].points) == len(a.points) + len(b.points)

def test_ball_leaving_the_right_edge_and_returning_is_one_shot():  # mirror of the above (x → 1 - x)

def test_reentry_far_from_the_predicted_path_stays_separate():
    a = Flight(left half as above); b = Flight(same b shifted down by 0.4)
    assert len(join_off_screen([a, b])) == 2

def test_ball_leaving_the_bottom_edge_is_not_joined():
    # a flight ending at y > 0.92 descending, and another starting at the bottom 0.5 s later
    assert len(join_off_screen([a, b])) == 2
```

The existing over-the-top tests must keep passing unchanged.

- [ ] **Step 2: Run** `pytest tests/test_shots.py -q`. Expected: the 4 new tests FAIL (NameError `join_off_screen`).
- [ ] **Step 3: Implement `join_off_screen`.** A flight whose last point is within `EDGE` of the left, right or top edge and moving toward that edge is a candidate. Fit `x(t)` linear and `y(t)` quadratic to its last ≤8 points. A later flight starting within `OFF_SCREEN_MAX` s whose first point is within `JOIN_TOL` of the prediction at its start time joins it. Take the nearest such match. Bottom-edge exits are never joined. Then point `join_over_top` and `pick_shots` at it.
- [ ] **Step 4: Run** `pytest -q`. Expected: all pass (100 + 4).
- [ ] **Step 5: Commit** `git commit -am "Trace through left/right/top edges: join flights across any side exit"`

---

### Task 2: ShotStats data and shots.json v3

**Files:**
- Modify: `shottracer/path.py`
- Test: `tests/test_path.py`

**Interfaces:**
- Produces:

```python
@dataclass
class ShotStats:
    method: str                       # "court" | "ball"
    release_t: float; apex_t: float; rim_t: float
    feet: tuple[float, float] | None  # normalized display point between the ankles at takeoff
    jump_in: float | None = None
    distance_ft: float | None = None
    angle_deg: float | None = None
    speed_mph: float | None = None
    peak_ft: float | None = None
    result: str | None = None         # "bucket" | "miss" | None
```
  `ShotEntry.stats: ShotStats | None = None`. `ClipShots.show_stats: bool = True`, `ClipShots.version = 3`. `clip_shots_to_dict` writes `"version": 3`, `"show_stats"` and per-shot `"stats"` (dict or null).

- [ ] **Step 1: Failing tests.** `test_v3_round_trip_keeps_stats_and_switch` (all fields equal after to_dict/from_dict, `feet` back as a tuple). `test_v2_file_loads_without_stats` (a v2 dict yields `stats is None` for every shot and `show_stats is True`). `test_v1_file_still_loads_as_one_shot`.
- [ ] **Step 2: Run** `pytest tests/test_path.py -q`. Expected: FAIL (ImportError ShotStats).
- [ ] **Step 3: Implement** the dataclass, `stats_to_dict` and `stats_from_dict` (None-safe), and the v3 read/write. Versions < 3 read as before.
- [ ] **Step 4: Run** `pytest -q`. Expected: all pass, including the server PUT tests.
- [ ] **Step 5: Commit** `"shots.json v3: per-shot stats and a stats switch"`

---

### Task 3: Court templates and camera math

**Files:**
- Create: `shottracer/court.py`
- Test: `tests/test_court.py`

**Interfaces:**
- Produces:
  - `COURTS: dict[str, Court]` with keys `"nba" | "ncaa" | "hs"`.
  - `Court(name, lines: list[Segment3])`: floor-line polylines sampled every 0.5 ft, as (x, y, 0) feet. Frame: origin at the baseline center, +y onto the court, z up. Includes baseline, lane sides, FT line, FT circle, and the 3-pt line incl. corners.
  - `RIM = (0.0, 5.25, 10.0)`.
  - `Camera(K: 3x3, R: 3x3, t: 3)` with `project(P: (N,3)) -> (N,2) px`, `ray(px: (N,2)) -> (origin(3), dirs(N,3))`, `look_at(eye, target, f_px, size) -> Camera` (classmethod, for tests and synthetic clips).
  - `ray_plane(origin, dirs, plane_point, plane_normal) -> (N,3)`.
  - `shot_plane(feet_xy_ft: (2,), rim=RIM) -> (point, normal)`: the vertical plane through the feet and the rim.

- [ ] **Step 1: Failing tests.** `test_project_then_ray_hits_the_floor_point` (a camera looking at the rim from (8, 30, 5.5) ft; project the template points, ray them back onto z=0, error < 1e-6 ft). `test_shot_plane_contains_feet_and_rim`. `test_nba_template_three_point_arc_is_23_75_from_rim` (arc points' distance to (0, 5.25) is 23.75 ± 0.01 where y > 14). `test_hs_has_no_corner_straight`.
- [ ] **Step 2: Run.** Expected: FAIL (module missing).
- [ ] **Step 3: Implement** with plain numpy. `project` uses K[R|t]. `ray` uses Rᵀ K⁻¹.
- [ ] **Step 4: Run** `pytest -q`. Expected: pass.
- [ ] **Step 5: Commit** `"Court templates and camera geometry"`

---

### Task 4: Court calibration from floor lines

**Files:**
- Create: `shottracer/calibrate.py`
- Modify: `shottracer/probe.py` (adds `focal_35mm: float | None` to ClipInfo, read from ffprobe format/stream tags whose key contains `focal_length` and `35mm`, else None)
- Modify: `tests/make_synthetic.py` (adds `make_court_clip(path, camera, court="nba", shot=Shot3D, shooter=True, lines=True, size=(540, 960), fps=30)` that renders a wood floor with the white template lines, a pole + rim ring, a stick-figure shooter (orange-free colors) and the ball following a known 3D ballistic path. It returns truth: camera, 3D ball positions, feet position, jump height and stats)
- Test: `tests/test_calibrate.py`

**Interfaces:**
- Consumes: `Court`, `Camera`, `RIM` (Task 3).
- Produces:
  - `floor_lines(img_bgr) -> np.ndarray (N,4)` px line segments of bright, low-saturation, thin floor markings.
  - `@dataclass Calibration(camera: Camera, court: str, error_px: float, matched: int)`.
  - `calibrate(frames: list[np.ndarray], rim_px: tuple[float, float], focal_px: float | None) -> Calibration | None`.
  - Constants `MAX_ERR = 0.012` (× image width, mean reprojection), `MIN_MATCHED = 3` (distinct template lines with inliers).

- [ ] **Step 1: Failing tests.**
  - `test_recovers_camera_on_synthetic_court` (NBA, camera behind and right of the shooter like IMG_3966). Feet-to-rim floor distance through the recovered camera is within 1 ft of truth, and court == "nba".
  - `test_picks_hs_court_when_drawn`.
  - `test_no_lines_returns_none` (a `lines=False` clip).
  - `test_focal_hint_none_still_calibrates`.
  - `test_probe_reads_focal_when_tagged` (a synthetic clip muxed with `-metadata:s:v com.apple.quicktime.camera.focal_length.35mm_equivalent=26` gives 26.0).
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Take the median image of the frames (removes the moving ball and shooter) and run `floor_lines` with an LSD/Hough method of your choice.
  - Hypothesize camera pose from the rim point (known 3D) plus line correspondences. Focal length: from `focal_35mm` (f_px = f35/36 × long-edge px) or searched over 0.6–1.6 × long edge.
  - Score each template by inlier coverage of projected template lines against the detected segments, then refine with Levenberg–Marquardt (`cv2.solvePnPRefineLM` on sampled correspondences, or scipy least_squares).
  - Return None if error > MAX_ERR or matched < MIN_MATCHED.
- [ ] **Step 4: Run** `pytest -q`. Expected: pass.
- [ ] **Step 5: Commit** `"Calibrate the camera from the court lines (NBA/NCAA/HS)"`

---

### Task 5: Real-clip calibration check

- [ ] **Step 1:** Run the calibration on hoop-04 and IMG_3966 (`scripts/try_stats.py`, created here with `--calib-only`). Draw the recovered template over the median frame into `samples/out/calib_*.png` and look at it. Expected: lines sit on the painted lines. If a clip fails, ledger it as a ruling with its reason. It will use the fallback, which is allowed by the spec.
- [ ] **Step 2: Commit** `"try_stats.py: calibration overlay"`

---

### Task 6: Shooter and jump from a pose model

**Files:**
- Create: `shottracer/shooter.py`
- Test: `tests/test_shooter.py`

**Interfaces:**
- Produces:
  - `PoseModel = Callable[[np.ndarray], list[np.ndarray]]`: per person, a (17,3) COCO keypoints array (x px, y px, conf).
  - `yolo_pose_model(weights="yolo11s-pose.pt") -> PoseModel` (lazy import, `pick_device`).
  - `@dataclass AnkleTrack(times: list[float], left: list[tuple|None], right: list[tuple|None])` in normalized display coords.
  - `find_shooter(info, release_t, release_xy, model, before=1.0, after=0.5) -> AnkleTrack | None`. It picks per frame the person whose ankle midpoint is nearest below release_xy (|dx| < 0.25, ankles below the ball), keeps continuity frame to frame, and needs ankle conf ≥ 0.3.
  - `takeoff_feet(track) -> (x, y) | None`: ankle midpoint averaged over the 0.3 s before the ankles start rising.
  - `ankle_rise_px(track) -> float | None`: standing ankle height (median of the first 0.3 s) minus the highest point, in normalized display units.

- [ ] **Step 1: Failing tests** with a fake PoseModel returning scripted keypoints. `test_picks_person_under_the_ball_not_the_rebounder`, `test_ankle_rise_matches_scripted_jump` (to 1e-6), `test_no_people_returns_none`, `test_low_confidence_ankles_ignored`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Frames are read with `iter_proxy(info, long_edge=960, t0, t1)`.
- [ ] **Step 4: Run** `pytest -q`. Expected: pass.
- [ ] **Step 5: Commit** `"Find the shooter's ankles with the pose model"`

---

### Task 7: Measure the stats (court method + ball fallback + result)

**Files:**
- Create: `shottracer/stats.py`
- Test: `tests/test_stats.py`

**Interfaces:**
- Consumes: `ShotPath`, `ShotStats` (Task 2), `Camera`, `shot_plane`, `ray_plane`, `RIM` (Task 3), `Calibration` (Task 4), `AnkleTrack`, `takeoff_feet`, `ankle_rise_px` (Task 6), `Flight.points` widths (ball size, normalized).
- Produces:
  - `measure_court(path, cal: Calibration, ankles: AnkleTrack | None, size_px: (W,H)) -> ShotStats`.
  - `measure_ball(path, ball_widths: list[tuple[float, float]], ankles, size_px) -> ShotStats`. The input list is (t, width normalized) and the method is "ball".
  - `shot_result(points3d_or_2d, rim, method) -> "bucket" | "miss" | None`.
  - `sane(s: ShotStats, rim_height_ft: float) -> bool` (rim height 10 ± 1.5 ft, distance 3–45 ft, speed 8–45 mph, angle 20–75°).
  - `measure(path, flight, cal, ankles, size_px) -> ShotStats`: court if `cal` gives a sane result, else ball. Values outside the sanity ranges become None.
  - `label(s: ShotStats) -> dict[str, str]` with keys jump, dist, angle, speed, peak, result (missing keys for None values). Uses the `≈` prefix when method == "ball".

- [ ] **Step 1: Failing tests** use the synthetic 3D shot (truth from Task 4's generator, projected with a known camera, no video needed).
  - `test_court_method_within_targets` (distance ±1 ft, peak ±1 ft, angle ±3°, speed ±1.5 mph, jump ±3 in).
  - `test_ball_method_within_fallback_targets`.
  - `test_bucket_when_ball_drops_through_rim`, `test_miss_when_ball_hits_front_and_bounces_out`, `test_unsure_gives_no_result`.
  - `test_bad_calibration_falls_back_to_ball` (camera with focal ×0.5).
  - `test_no_shooter_keeps_arc_stats_drops_jump_and_distance`.
  - `test_labels`: `label(...)` gives `{"jump": "↑ 12″ jump", "dist": "24 ft", "angle": "52°", "speed": "21 mph", "peak": "peak 16 ft", "result": "Bucket"}`, and with method "ball" gives `"≈24 ft"`, `"≈52°"`, `"≈21 mph"`, `"peak ≈16 ft"`, `"↑ ≈12″ jump"`. The result is never prefixed.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
  - **Court:** ray each path point onto `shot_plane(feet)`. Use the plane through the rim and the ball's floor-projected release when the feet are missing. Fit x, y, z(t) with z quadratic at fixed g=32.17. Velocity at release gives angle and speed. Peak = max z. Distance = |feet − rim floor point|. Jump = ankle rise: ankle rays on a vertical plane at the feet, perpendicular to the camera's view.
  - **Ball:** ft-per-px at each time = 9.4/12 ÷ (width × W). The vertical scale comes from the gravity fit. Depth comes from width change (pinhole: depth ∝ 1/width), with focal estimated from rim-height consistency.
  - **Result:** in court mode, 3D within 0.75 ft of the rim center when crossing z=10 going down, then below z=9.5 ⇒ bucket. Outside 1.25 ft, or z rising again after reaching the rim ⇒ miss. Else None. Ball mode uses the 2D equivalent around the rim end, scaled by ball width.
- [ ] **Step 4: Run** `pytest -q`. Expected: pass.
- [ ] **Step 5: Commit** `"Measure shot stats: court method, ball fallback, Bucket/Miss"`

---

### Task 8: Compute stats during the scan

**Files:**
- Modify: `shottracer/autoshot.py` (adds `shot_stats(info, flight, path, pose_model) -> ShotStats | None`)
- Modify: `server.py` (`get_pose_model()` like `get_model()`; scan job stores `ShotEntry(p, stats=...)`; progress 0.8→1.0 covers trace + stats)
- Modify: `run.sh` (downloads `yolo11s-pose.pt` next to `yolo11s.pt`)
- Test: `tests/test_autoshot.py`, `tests/test_server.py`

**Interfaces:**
- Consumes: Tasks 4, 6, 7.
- Produces: `shot_stats(...)`. It reads ~1 s of frames around release for `calibrate`, using that shot's own frames only. Then it calls `find_shooter` and `measure`. It never raises: any failure returns stats with only what could be measured, or None.

- [ ] **Step 1: Failing tests.**
  - `test_scan_saves_stats_for_each_shot` (synthetic court clip, fake pose model via monkeypatch). The shot has stats, method "court", and a distance within 1 ft.
  - `test_each_shot_uses_its_own_calibration`: a two-shot synthetic clip whose camera pans between shots; both distances within 1 ft.
  - `test_stats_failure_does_not_break_scan` (pose model raises; the shot still saved).
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest -q`. Expected: pass.
- [ ] **Step 5: Commit** `"Scan computes each shot's stats"`

---

### Task 9: Draw the stats on export

**Files:**
- Create: `shottracer/stats_draw.py`
- Modify: `shottracer/draw.py` (`draw_shots` composites stats when `clip.show_stats`; `shot_phase` returns a changing label at each stat's appear time so export renders a new frame there)
- Test: `tests/test_stats_draw.py`, `tests/test_render.py`

**Interfaces:**
- Consumes: `ShotStats`, `label` (Task 7), `tracer_opacity`.
- Produces:
  - `draw_stats(path, stats, style, t, size) -> RGBA premultiplied uint8`.
  - `APPEAR = 0.15` s fade-in per pill.
  - Appearance times: jump, dist, angle, speed at `release_t`; peak at `apex_t`; result at `rim_t`.
  - Layout as mockup C (`/home/claude/spike/mock_c.py` is the reference):
    - **Angle:** dashed horizontal + arc at the release point, with the angle and speed pills on the side away from the ball's travel.
    - **Peak:** pill above the apex, pinned to y ≥ 0 if the apex is off-frame.
    - **Result:** green `#1f9e54` Bucket or grey `#6b7076` Miss, beside the rim end.
    - **Feet:** jump then distance pills by `stats.feet`. When feet is None they're omitted.
  - Pills are kept inside the frame.

- [ ] **Step 1: Failing tests.**
  - `test_no_pills_before_release` (alpha sum 0 in the pill boxes at release − 0.05).
  - `test_peak_appears_only_after_apex`.
  - `test_result_pill_green_for_bucket_grey_for_miss` (sample the pill center color).
  - `test_missing_value_draws_no_pill`.
  - `test_pills_fade_with_tracer` (opacity 0 after hold+fade).
  - `test_switch_off_draws_only_tracer` (equals the tracer-only frame).
  - `test_export_with_stats_runs` (the render test with stats set; output decodes).
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** with cairo, DejaVu Sans, sizes scaled from width (pill text = 0.03 × W).
- [ ] **Step 4: Run** `pytest -q`. Expected: pass.
- [ ] **Step 5: Commit** `"Draw the stats one at a time on the export"`

---

### Task 10: Phone UI — stats switch and live preview

**Files:**
- Modify: `web/index.html`
- Test: `tests/test_server.py` (adds `test_put_shots_keeps_stats_and_switch`)

- [ ] **Step 1: Failing test.** PUT a v3 body with `show_stats: false` and stats. GET returns both unchanged.
- [ ] **Step 2: Run.** Expected: FAIL only if the server drops fields. If it passes straight away, the test pins Task 2's behaviour; ledger that.
- [ ] **Step 3: Implement.** A "Stats" toggle next to Broadcast/Glow, plus canvas pills in `drawShot` mirroring `stats_draw.py` (same times, labels, colors, ≈). Labels come from a JS `label()` matching Python's.
- [ ] **Step 4: Run** `pytest -q`. Then load the page in a headless browser on the synthetic court clip and screenshot at release+0.1 and rim+0.1. Expected: pills match the export frame.
- [ ] **Step 5: Commit** `"Phone UI: stats switch and live stat pills"`

---

### Task 11: Real clips and docs

**Files:**
- Modify: `scripts/try_stats.py`, `README.md`

- [ ] **Step 1:** Run the full pipeline (fake pose disabled, real `yolo11s-pose.pt`) on hoop-04 and IMG_3966. Write contact sheets to `samples/out/`.
  - Expected: hoop-04 distance > 23 ft and result Bucket. IMG_3966 gives 3 Buckets with distances within 2 ft of each other.
  - If not, use systematic-debugging and record rulings.
- [ ] **Step 2:** README: stats section, accuracy, the ≈ meaning, and pose weights.
- [ ] **Step 3: Commit** `"Stats: real-clip check script and README"`

---

## Final checks

- `pytest -q`. Expected: all pass.
- Sync to the Mac (tar method) and run `./run.sh`. The pose weights download. Run one export from the phone.
