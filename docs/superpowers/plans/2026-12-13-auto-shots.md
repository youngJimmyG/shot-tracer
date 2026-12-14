# Automatic Shots Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upload a clip and get every shot (≤ 5) traced from release to the rim with no taps, each tracer dissolving after it lands.

**Architecture:** A detector scan (YOLO11s "sports ball") over the tracking proxy produces per-frame ball boxes; `shots.py` links them into flights and picks the shots; each shot is filled out by the existing tracker (forward to the rim, backward to the release) and the existing arc fit. A `ClipShots` file holds all shots with one shared style (now with hold/fade); drawing, export, server and page move from one path to a list of shots.

**Tech Stack:** existing (Python, FastAPI, OpenCV, cairo, ffmpeg) + `ultralytics` (YOLO11s COCO weights from Ultralytics' official release).

**Spec:** `docs/superpowers/specs/2026-12-13-auto-shots-design.md`

## Global Constraints

- At most 5 shots per clip; if more qualify, keep the 5 tallest arcs, ordered by time.
- Shot rule: ≥ 8 points, moves > 12% of the frame, highest point above 35% of frame height (y < 0.35).
- Detector: class "sports ball" (COCO 32), confidence ≥ 0.1, proxy long edge 960; every frame for clips ≤ 30 fps, every other frame above.
- Shots end where the flight ends: no fitted extension after the last sighting (extend = 0).
- Dissolve defaults: hold 1.0 s, fade 1.0 s (linear opacity); both adjustable.
- Saved format version 2; a version 1 single-path file still loads (as one shot).
- Model weights only from Ultralytics' official release; the model sits behind a plain callable so it can be swapped (Core ML later).
- Core logic never imports FastAPI. All earlier export rules still hold.

## Review Focus

1. **Clip with no shots** (only dribbling/passes): page says "No shots found…", export disabled, no crash. Pinned in Task 6.
2. **Next shot starts before the last tracer has faded**: both tracers drawn. Pinned in Task 5.
3. **Shot cut off by the start or end of the clip**: traced with what's there, no error. Pinned in Task 3.
4. **More than 5 qualifying flights**: keep the 5 tallest, in time order. Pinned in Task 2.
5. **60 fps clip**: scanned at every other frame, gaps filled by the tracker. Pinned in Task 1.

---

### Task 1: Detector scan

**Files:** Create `shottracer/ball_model.py`, `tests/test_ball_model.py`; modify `requirements.txt` (add `ultralytics`)

**Interfaces:**
- Produces:
  - `Box = tuple[float, float, float, float]` — (cx, cy, width, confidence), cx/cy/width normalized to the display frame
  - `@dataclass FrameDets: t: float; boxes: list[Box]`
  - `BallModel = Callable[[np.ndarray], list[tuple[float, float, float, float]]]` — BGR image → (cx, cy, w, conf) in pixels
  - `yolo_model(weights: str = os.environ.get("SHOTTRACER_MODEL", "yolo11s.pt"), conf: float = 0.1) -> BallModel` (lazy-imports ultralytics, class 32, imgsz 960)
  - `scan(info: ClipInfo, model: BallModel, progress: Callable[[float], None] | None = None) -> list[FrameDets]`

- [ ] **Step 1: Failing tests** with a fake model that returns the synthetic truth position (from the proxy frame's orange blob via `tests/helpers.orange_center`):
  - `test_scan_returns_normalized_boxes_per_frame(sdr_clip)`: every frame between 0.6 and 1.9 s has one box within 0.02 of `truth_at(t)`.
  - `test_scan_uses_every_other_frame_above_30fps(tmp_path)`: a 60 fps synthetic clip (`make_clip(fps=60)`) → number of `FrameDets` ≈ half the frame count (±2).
  - `test_scan_reports_progress(sdr_clip)`: progress called, last value 1.0.
  - `test_yolo_model_finds_ball_in_sample` (skipped unless `samples/basketball/hoop-03-behind-shooter-3-shots-hdr.mov` and `ultralytics` exist): frame at 2.6 s has a box with conf ≥ 0.1.
- [ ] **Step 2:** `pytest tests/test_ball_model.py -q` → FAIL (import).
- [ ] **Step 3:** Implement. `scan` iterates `iter_proxy(info, long_edge=960)`, skips odd frames when `info.avg_fps > 30`, normalizes boxes by the proxy size.
- [ ] **Step 4:** → PASS. **Step 5:** commit `"detector scan"`.

### Task 2: Flights and shot picking

**Files:** Create `shottracer/shots.py`, `tests/test_shots.py`

**Interfaces:**
- Consumes: `FrameDets`, `Box`
- Produces: `@dataclass Flight: points: list[tuple[float, float, float, float]]` (t, x, y, width) with properties `start_t`, `end_t`, `top` (min y); `link_flights(frames: list[FrameDets]) -> list[Flight]`; `pick_shots(flights: list[Flight], max_shots: int = 5) -> list[Flight]`

- [ ] **Step 1: Failing tests** on hand-built `FrameDets` lists (30 fps):
  - `test_rising_arc_is_a_shot`: parabola from (0.6, 0.6) up to y 0.2 and down to (0.3, 0.3) → 1 shot.
  - `test_low_pass_is_not_a_shot`: arc whose top is y 0.5 → 0 shots.
  - `test_parked_ball_is_not_a_shot`: same box every frame for 3 s → 0 shots.
  - `test_two_balls_in_the_air_link_separately`: a shot arc plus a pass crossing below it at the same times → 2 flights, 1 shot.
  - `test_more_than_five_keeps_five_tallest_in_time_order`: 7 shot arcs with tops 0.10…0.34 → 5 shots, the 5 lowest-`top`, sorted by `start_t`.
  - `test_short_gap_does_not_split_a_flight`: one arc with 4 missing frames in the middle → 1 flight.
- [ ] **Step 2:** → FAIL. **Step 3:** Implement greedy linking: a box joins the flight whose last point is within `0.06 + 0.5·dt` (dt ≤ 0.2 s), nearest first; otherwise starts a new flight. Shot rule from Global Constraints. **Step 4:** → PASS. **Step 5:** commit `"flights and shot picking"`.

### Task 3: Trace a shot release-to-rim

**Files:** Modify `shottracer/track.py`, `shottracer/arc.py`; create `shottracer/autoshot.py`; tests `tests/test_autoshot.py`, additions to `tests/test_track.py`, `tests/test_arc.py`

**Interfaces:**
- Consumes: `Flight`, `track`, `fit_path`
- Produces:
  - `track(..., backward: bool = False, seed_r: float | None = None)` — backward walks frames in reverse from `seed_t` (window `seed_t - max_seconds … seed_t`); `seed_r` (proxy px) sizes the seed blob instead of a tap search
  - `fit_path(obs, fps, extend: float = EXTEND_AFTER)`
  - `trace_shot(info: ClipInfo, flight: Flight) -> ShotPath` in `autoshot.py`

- [ ] **Step 1: Failing tests:**
  - `test_track_backward_reaches_the_release(sdr_clip)`: `track(..., seed_t=1.2, backward=True)` → earliest observation t ≤ 0.55, on the truth arc (< 0.02).
  - `test_fit_path_without_extension_ends_at_last_sighting`: `fit_path(obs, 30, extend=0).end_t == obs[-1].t`.
  - `test_trace_shot_covers_release_to_end(sdr_clip)`: flight built from truth for 0.9–1.6 s only → path `start_t ≤ 0.55`, `end_t ≥ 1.95`, max error < 0.02.
  - `test_trace_shot_cut_by_clip_start(tmp_path)`: synthetic clip whose ball is visible from t = 0 (flight starts at the first frame) → path starts at 0, no error.
  - `test_trace_shot_stops_at_pass_back(pass_back_clip)`: flight 0.9–1.6 → `end_t ≤ 2.001`.
- [ ] **Step 2:** → FAIL. **Step 3:** Implement. `trace_shot`: seed the tracker at the flight's last point (forward) and first point (backward) with `seed_r` = box width·W/2; merge flight points + both tracks (dedupe by time); `fit_path(..., extend=0)`. **Step 4:** full suite → PASS. **Step 5:** commit `"trace a shot release to rim"`.

### Task 4: Dissolve

**Files:** Modify `shottracer/path.py` (Style gets `hold: float = 1.0`, `fade: float = 1.0`), `shottracer/draw.py`; tests in `tests/test_draw.py`, `tests/test_path.py`

**Interfaces:** Produces `draw_frame(path, t, size)` that also applies the dissolve; `tracer_opacity(path: ShotPath, t: float) -> float` (1 until `end_t + hold`, linear to 0 at `end_t + hold + fade`, 0 after).

- [ ] **Step 1: Failing tests:** `test_full_opacity_until_hold_ends`, `test_half_way_through_fade_is_half` (0.5 ± 0.02 at end+hold+fade/2), `test_gone_after_fade` (`draw_frame(...)[...,3].max() == 0` at end+hold+fade+0.01), `test_old_path_json_without_hold_fade_loads_with_defaults`.
- [ ] **Step 2:** → FAIL. **Step 3:** implement (multiply the premultiplied RGBA by the opacity). **Step 4:** → PASS. **Step 5:** commit `"tracer dissolve"`.

### Task 5: ClipShots and multi-shot export

**Files:** Modify `shottracer/path.py`, `shottracer/render.py`, `shottracer/draw.py`; tests in `tests/test_path.py`, `tests/test_render.py`

**Interfaces:**
- Produces:
  - `@dataclass ShotEntry: path: ShotPath; enabled: bool = True`
  - `@dataclass ClipShots: shots: list[ShotEntry]; style: Style; version: int = 2`
  - `save_clip_shots(c, file)`, `load_clip_shots(file) -> ClipShots` (v1 single-path file → one enabled shot with that path's style)
  - `draw_shots(clip: ClipShots, t: float, size) -> np.ndarray` (RGBA premultiplied; enabled shots only, each drawn with `clip.style`, composited "over")
  - `export(info, clip: ClipShots, out_file, progress=None)` (replaces the single-path signature)

- [ ] **Step 1: Failing tests:**
  - `test_round_trip_clip_shots`, `test_v1_file_loads_as_one_shot`.
  - `test_overlapping_tracers_both_drawn`: shot A ends 1.0 (hold 1, fade 1), shot B starts 1.5 → at t = 1.8 alpha near both paths' points.
  - `test_disabled_shot_not_drawn`.
  - `test_export_two_shots_then_dissolve(sdr_clip, tmp_path)`: two shots on the synthetic clip (0.5–1.2 and 1.3–2.0, hold 0.2, fade 0.2) → exported frame at 1.0 shows tracer 1, frame at 2.9 shows no tracer (diff to source < 25).
- [ ] **Step 2:** → FAIL. **Step 3:** implement; `export` writes a unique overlay frame only while some enabled tracer is growing or fading, and holds the previous image otherwise (same concat approach). Update `scripts/try_sample.py` and existing tests to wrap a single path in `ClipShots`. **Step 4:** full suite → PASS. **Step 5:** commit `"multi-shot export"`.

### Task 6: Server

**Files:** Modify `server.py`; tests `tests/test_server.py`

**Interfaces:**
- Consumes: `scan`, `link_flights`, `pick_shots`, `trace_shot`, `ClipShots`
- Produces API:
  - `POST /api/clips/{id}/scan` → `{job}`; job finds shots and saves `shots.json`
  - `GET /api/clips/{id}/shots` → ClipShots JSON (404 before a scan)
  - `PUT /api/clips/{id}/shots` → save (toggles, style, hold/fade)
  - `POST /api/clips/{id}/export` → uses `shots.json`; 409 if none or none enabled
  - `server.get_model()` returns the model (tests monkeypatch it)

- [ ] **Step 1: Failing tests** (fake model = synthetic truth): scan job reaches `done` and `/shots` has 1 shot; `test_clip_with_no_shots_reports_zero` (fake model returns nothing → `shots == []`, export → 409 `"no shots"`); PUT disables the shot → export 409; export with one enabled shot downloads an MP4.
- [ ] **Step 2:** → FAIL. **Step 3:** implement; the old `/track` and `/path` endpoints are removed. **Step 4:** → PASS. **Step 5:** commit `"server: automatic shots"`.

### Task 7: Page

**Files:** Modify `web/index.html`

- [ ] **Step 1:** After upload the page starts the scan ("Finding shots…" with progress). Result: "Found N shots" (or "No shots found. Make sure the ball is visible in the air." with Choose another clip), an orange mark per shot on the scrub bar, a row of shot chips (tap to switch a shot off/on, tap-and-hold not needed), Broadcast/Glow, colors, **Stays** (hold 0–3 s) and **Fades** (0–3 s) sliders, Export. Preview draws every enabled shot with the same dissolve as `draw.py`. The tap-the-ball step is gone.
- [ ] **Step 2: Verify** with Playwright at 390×844 against `samples/basketball/hoop-03-behind-shooter-3-shots-hdr.mov` (real model): "Found 3 shots", preview tracer on the ball at 2.6 s, gone at ~6 s, export downloads. Screenshot each state.
- [ ] **Step 3:** commit `"page: automatic shots"`.

### Task 8: Real clips on the Mac setup

**Files:** Modify `run.sh`, `README.md`, `scripts/try_sample.py` (→ automatic: `try_sample.py <clip>`)

- [ ] **Step 1:** `try_sample.py <clip>` runs scan → shots → trace → export and prints the scan time and shots found; writes the contact sheet per shot.
- [ ] **Step 2:** Run on hoop-03 (expect 3 shots), hoop-02 (expect ≥ 4 shots, no passes), hoop-01 (expect 1 shot). Pass = every expected shot traced release to rim in its sheet; record scan times.
- [ ] **Step 3:** `run.sh` installs `ultralytics` into `.venv` and downloads `yolo11s.pt` on first run; README updated (no taps, hold/fade).
- [ ] **Step 4:** commit `"auto shots: real-clip check, setup"`; update the board card.
