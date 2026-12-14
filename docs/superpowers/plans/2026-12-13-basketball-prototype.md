# Shot Tracer — Basketball Prototype Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A web app on the Mac mini where Michael picks an iPhone basketball clip on his phone, taps the ball at release, sees a tracer preview, and downloads a finished MP4 with the tracer burned in.

**Architecture:** A Python package (`shottracer/`) does the work in four stages: probe the clip, decode a small SDR tracking proxy, track the tapped ball and fit a flight arc into a `ShotPath`, then render the tracer as transparent overlay frames that ffmpeg composites onto the original video at full quality. A FastAPI server exposes those stages, and one mobile web page drives them and previews the path live over the video.

**Tech Stack:** Python 3.11+, FastAPI + uvicorn, OpenCV (headless), numpy, cairocffi, ffmpeg/ffprobe (system), pytest. Front end: one HTML file, vanilla JS, canvas.

**Spec:** `docs/superpowers/specs/2026-12-13-shot-tracer-design.md`

## Global Constraints

- One shot (one tracer) per clip.
- Sport is basketball only in this plan; the `sport` field exists and is always `"basketball"`.
- Output keeps source resolution, frame rate, display orientation and color: HDR (HLG/BT.2020, 10-bit) in → HDR out; SDR in → SDR out, never tagged HDR.
- Output is HEVC in an MP4 with the `hvc1` tag (needed for iPhone Photos).
- Server listens on port 7790 (HTTP) and 7791 (HTTPS, self-signed cert in `certs/`, same approach as the voice app).
- All times are seconds from clip start, taken from frame timestamps, never frame index × fps (iPhone clips are variable frame rate).
- All positions in `ShotPath` are normalized 0–1 in **display orientation** (after rotation), origin top-left.
- `samples/`, `uploads/`, `exports/` and video files are never committed.
- Tracking and drawing code must not import FastAPI; the server is a thin layer, so Phase B (iPhone) can port the core.

## Review Focus

1. **Rotated iPhone clips** (rotation −90, like hoop-01): the tap, the path and the export must all be upright and line up. Pinned in Task 2 and Task 7.
2. **Variable frame rate** (hoop-01 averages 59.98fps): tracer must stay on the ball at the end of the clip, not drift. Pinned in Task 2 and Task 7.
3. **Ball lost for a long stretch** (glare, net, out of frame): the fitted arc must not fly off-screen or past the time the ball was last seen + 0.5s. Pinned in Task 5.
4. **Other balls in frame** (shooting machine in hoop-02): tracking must stay on the tapped ball. Pinned in Task 4.
5. **SDR clip with untagged transfer** (hoop-02 reports `color_transfer=unknown`): treat as SDR BT.709 and do not tag output as HDR. Pinned in Task 1 and Task 7.

---

## File Structure

```
shottracer/
  __init__.py
  probe.py      # ClipInfo from ffprobe
  proxy.py      # decode SDR, upright, scaled tracking frames with timestamps
  detect.py     # ball candidates in a frame (orange blob + motion)
  track.py      # follow the tapped ball across frames
  arc.py        # fit flight arc, fill gaps, smooth → ShotPath
  path.py       # ShotPath / Style dataclasses + JSON read/write
  draw.py       # draw tracer onto an RGBA canvas (cairo)
  render.py     # overlay frames → ffmpeg composite → export MP4
  jobs.py       # background export jobs
server.py       # FastAPI app
web/index.html  # phone UI
tests/
  conftest.py   # synthetic clip fixtures
  make_synthetic.py
  test_*.py
scripts/
  try_sample.py # run the pipeline on a real clip from samples/
run.sh
requirements.txt
```

---

### Task 1: Project setup, synthetic clips and probe

**Files:**
- Create: `requirements.txt`, `shottracer/__init__.py`, `shottracer/probe.py`, `tests/make_synthetic.py`, `tests/conftest.py`, `tests/test_probe.py`

**Interfaces:**
- Produces:
  - `@dataclass ClipInfo: path: str; width: int; height: int` (display orientation, after rotation) `; coded_width: int; coded_height: int; rotation: int` (0/90/180/270, clockwise to make upright) `; duration: float; avg_fps: float; hdr: bool; color_transfer: str; color_primaries: str; color_space: str; pix_fmt: str`
  - `probe(path: str) -> ClipInfo`
  - `make_clip(path, *, size=(360, 640), fps=30, duration=3.0, rotation=0, hdr=False, vfr=False, distractors=0, gap=None) -> dict` — writes an HEVC .mov with an orange ball (radius 10 px) on a known parabola from t=0.5 to t=2.0 s; returns ground truth `{"times": [...], "xy": [(x, y) normalized display coords]}`. `gap=(t0, t1)` hides the ball in that window; `distractors` adds stationary orange balls; `vfr` jitters timestamps ±2 ms.
  - pytest fixtures in `conftest.py`: `sdr_clip`, `hdr_rotated_clip` (hdr=True, rotation=90 as metadata −90), `vfr_clip`, `distractor_clip` (distractors=3), `gap_clip` (gap=(1.0, 1.4)). Session-scoped, written to `tmp_path_factory`.

- [ ] **Step 1: Write failing tests** in `tests/test_probe.py`

```python
def test_rotated_hdr_clip_reports_display_size_and_hdr(hdr_rotated_clip):
    info = probe(hdr_rotated_clip.path)
    assert (info.coded_width, info.coded_height) == (640, 360)
    assert (info.width, info.height) == (360, 640)
    assert info.rotation in (90, 270)
    assert info.hdr is True and info.color_transfer == "arib-std-b67"

def test_sdr_clip_with_unknown_transfer_is_not_hdr(sdr_clip):
    info = probe(sdr_clip.path)   # sdr fixture written with no transfer tag
    assert info.hdr is False

def test_duration_and_fps(sdr_clip):
    info = probe(sdr_clip.path)
    assert abs(info.duration - 3.0) < 0.05
    assert abs(info.avg_fps - 30) < 0.5
```

- [ ] **Step 2:** `pytest tests/test_probe.py -v` → FAIL (import error).
- [ ] **Step 3: Implement** `make_clip` (draw with OpenCV, pipe raw frames to ffmpeg; HDR via `-pix_fmt yuv420p10le -color_trc arib-std-b67 -color_primaries bt2020 -colorspace bt2020nc`; rotation via `-display_rotation` on input or `-metadata:s:v rotate`; VFR via `-vsync vfr` with a timestamps file) and `probe` (ffprobe JSON; rotation from `side_data_list[].rotation` or `tags.rotate`; `hdr = transfer in {"arib-std-b67", "smpte2084"}`).
- [ ] **Step 4:** `pytest tests/test_probe.py -v` → PASS.
- [ ] **Step 5:** Commit `"probe + synthetic test clips"`.

### Task 2: Tracking proxy

**Files:** Create `shottracer/proxy.py`, `tests/test_proxy.py`

**Interfaces:**
- Consumes: `ClipInfo`, `probe`
- Produces: `@dataclass ProxyFrame: t: float; image: np.ndarray` (uint8 BGR, upright, long edge ≤ 960) and `iter_proxy(info: ClipInfo, long_edge: int = 960, t0: float = 0.0, t1: float | None = None) -> Iterator[ProxyFrame]`

- [ ] **Step 1: Write failing tests**

```python
def test_proxy_frames_are_upright_and_scaled(hdr_rotated_clip):
    frames = list(iter_proxy(probe(hdr_rotated_clip.path), long_edge=320))
    h, w = frames[0].image.shape[:2]
    assert (w, h) == (180, 320)
    assert frames[0].image.dtype == np.uint8

def test_proxy_timestamps_come_from_the_file(vfr_clip):
    ts = [f.t for f in iter_proxy(probe(vfr_clip.path))]
    assert ts == sorted(ts)
    assert abs(ts[-1] - vfr_clip.truth["last_pts"]) < 0.002

def test_ball_is_where_truth_says_in_rotated_clip(hdr_rotated_clip):
    # center of the orange blob in the proxy matches ground truth within 2% of width
```

- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3: Implement** with one ffmpeg process: let ffmpeg autorotate; for HDR add `zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable,zscale=t=bt709:m=bt709:r=tv,format=bgr24`; scale with `scale=-2:...`; read timestamps with `-vf showinfo` on stderr or `-copyts` + `-f framemd5`-free approach: output `-f rawvideo` and read pts from a parallel `ffprobe -show_entries frame=pts_time` call. Clip window via `-ss`/`-to` before `-i`.
- [ ] **Step 4:** run → PASS.
- [ ] **Step 5:** Commit `"tracking proxy"`.

### Task 3: Ball candidates

**Files:** Create `shottracer/detect.py`, `tests/test_detect.py`

**Interfaces:**
- Produces: `@dataclass Candidate: x: float; y: float; r: float; score: float` (pixels in proxy frame) and `class Detector(Protocol): def detect(self, frame: np.ndarray, prev: np.ndarray | None, roi: tuple[int,int,int,int] | None) -> list[Candidate]`; implementation `BlobDetector()`.

- [ ] **Step 1: Write failing tests**: synthetic frame with one orange ball at (100, 200) → a candidate within 3 px; frame with no ball → `[]`; moving ball vs stationary distractor → moving one scores higher when `prev` is given; ROI excludes balls outside it.
- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3: Implement** `BlobDetector`: HSV mask for basketball orange (H 5–25, S ≥ 90, V ≥ 60, tune on samples), morphology open, contours with circularity ≥ 0.6; score = circularity × (1 + motion fraction inside the blob from `absdiff(prev)`).
- [ ] **Step 4:** run → PASS.
- [ ] **Step 5:** Commit `"ball candidate detector"`.

### Task 4: Tracker

**Files:** Create `shottracer/track.py`, `tests/test_track.py`

**Interfaces:**
- Consumes: `iter_proxy`, `Detector`, `Candidate`
- Produces: `@dataclass Observation: t: float; x: float; y: float` (normalized display coords) and `track(info: ClipInfo, seed_t: float, seed_xy: tuple[float, float], detector: Detector | None = None, max_seconds: float = 4.0) -> list[Observation]`

- [ ] **Step 1: Write failing tests**

```python
def test_tracks_synthetic_ball(sdr_clip):
    obs = track(probe(sdr_clip.path), 0.6, sdr_clip.truth_at(0.6))
    assert max_error(obs, sdr_clip.truth) < 0.02
    assert obs[-1].t > 1.9

def test_stays_on_tapped_ball_with_distractors(distractor_clip):
    obs = track(probe(distractor_clip.path), 0.6, distractor_clip.truth_at(0.6))
    assert max_error(obs, distractor_clip.truth) < 0.02

def test_tap_a_little_off_the_ball_still_locks_on(sdr_clip):
    x, y = sdr_clip.truth_at(0.6)
    obs = track(probe(sdr_clip.path), 0.6, (x + 0.02, y + 0.02))
    assert max_error(obs, sdr_clip.truth) < 0.02

def test_gap_leaves_no_observations_inside_it(gap_clip):
    obs = track(probe(gap_clip.path), 0.6, gap_clip.truth_at(0.6))
    assert not [o for o in obs if 1.05 < o.t < 1.35]
    assert any(o.t > 1.5 for o in obs)       # re-acquired after the gap
```

- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3: Implement**: start at the proxy frame nearest `seed_t`, take the candidate nearest the tap within 6% of frame width; then predict with constant velocity + gravity (estimate acceleration once ≥ 3 points), search an ROI that grows each missed frame; accept the best-scoring candidate within the gate; stop after 0.75 s with no detection or at `max_seconds`. Track forward only (release → end).
- [ ] **Step 4:** run → PASS.
- [ ] **Step 5:** Commit `"ball tracker"`.

### Task 5: Arc fit and ShotPath

**Files:** Create `shottracer/path.py`, `shottracer/arc.py`, `tests/test_arc.py`, `tests/test_path.py`

**Interfaces:**
- Consumes: `Observation`
- Produces:
  - `@dataclass PathPoint: t: float; x: float; y: float; source: str` (`"detected"` | `"fitted"`)
  - `@dataclass Style: name: str = "broadcast"` (`"broadcast"` | `"glow"`) `; color: str = "#ff6a1a"; width: float = 0.008` (fraction of display width)
  - `@dataclass ShotPath: version: int = 1; sport: str = "basketball"; start_t: float; end_t: float; points: list[PathPoint]; style: Style`
  - `save_path(p: ShotPath, file: str) -> None`, `load_path(file: str) -> ShotPath`
  - `fit_path(obs: list[Observation], fps: float) -> ShotPath` — points at `fps` spacing from first to last usable time
  - `trim(p: ShotPath, start_t: float, end_t: float) -> ShotPath`

- [ ] **Step 1: Write failing tests**

```python
def test_fills_gap_on_the_true_arc(gap_clip):
    p = fit_path(observations_from_truth(gap_clip, drop=(1.0, 1.4)), fps=30)
    assert max_error(p.points, gap_clip.truth) < 0.01
    assert {pt.source for pt in p.points if 1.05 < pt.t < 1.35} == {"fitted"}

def test_never_extends_past_last_sighting_plus_half_second():
    p = fit_path(obs_ending_at(1.2), fps=30)
    assert p.end_t <= 1.7
    assert all(-0.1 <= pt.x <= 1.1 and -0.1 <= pt.y <= 1.1 for pt in p.points)

def test_jittery_detections_come_out_smooth():
    p = fit_path(truth_with_noise(sigma=0.004), fps=30)
    assert max_second_difference(p.points) < 0.002

def test_json_round_trip(tmp_path):
    save_path(sample_path(), tmp_path / "p.json"); assert load_path(tmp_path / "p.json") == sample_path()
```

- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3: Implement** `fit_path`: fit x(t) and y(t) each as quadratics by least squares with 2-pass outlier rejection (residual > 3× median); where detections exist, output the detection smoothed toward the fit (Savitzky–Golay, window 7); inside gaps and up to 0.5 s past the last detection, output the fit; clip to the frame ±10%.
- [ ] **Step 4:** run → PASS.
- [ ] **Step 5:** Commit `"arc fit and ShotPath"`.

### Task 6: Tracer drawing

**Files:** Create `shottracer/draw.py`, `tests/test_draw.py`

**Interfaces:**
- Consumes: `ShotPath`, `Style`
- Produces: `draw_frame(path: ShotPath, t: float, size: tuple[int, int]) -> np.ndarray` — RGBA uint8, premultiplied alpha, the tracer as it should look at time `t` (line from `start_t` up to the ball at `t`, bright head, trail fading over the oldest 40% of the line; fully drawn and holding after `end_t`)

- [ ] **Step 1: Write failing tests**: before `start_t` → alpha all zero; at mid-flight → non-zero alpha near the path point at `t`, zero beyond it; after `end_t` → whole path drawn; `"glow"` style has more non-zero alpha pixels than `"broadcast"` at the same `t`; output size equals `size`.
- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3: Implement** with cairocffi antialiased strokes; glow = stroke drawn at quarter size, `cv2.GaussianBlur`, upscaled and added under the core line.
- [ ] **Step 4:** run → PASS.
- [ ] **Step 5:** Commit `"tracer drawing"`.

### Task 7: Export render

**Files:** Create `shottracer/render.py`, `tests/test_render.py`

**Interfaces:**
- Consumes: `ClipInfo`, `ShotPath`, `draw_frame`
- Produces: `export(info: ClipInfo, path: ShotPath, out_file: str, progress: Callable[[float], None] | None = None) -> str`

- [ ] **Step 1: Write failing tests**

```python
def test_hdr_rotated_export_keeps_format(hdr_rotated_clip, tmp_path):
    out = export(info := probe(hdr_rotated_clip.path), sample_path_for(hdr_rotated_clip), tmp_path / "o.mp4")
    o = probe(out)
    assert (o.width, o.height) == (info.width, info.height) and o.rotation == 0
    assert o.hdr and o.color_transfer == "arib-std-b67" and o.pix_fmt.endswith("10le")
    assert abs(o.avg_fps - info.avg_fps) < 0.1 and codec_tag(out) == "hvc1"

def test_sdr_export_stays_sdr(sdr_clip, tmp_path):
    assert probe(export(...)).hdr is False

def test_tracer_lands_on_the_ball_at_the_end_of_a_vfr_clip(vfr_clip, tmp_path):
    # grab the exported frame at t=1.9; the tracer head pixel is within 2% of truth_at(1.9)
```

- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3: Implement**: render overlay PNG frames at display size for every output frame time (read source frame times once via ffprobe; draw only frames between `start_t` and clip end — before `start_t` use one empty frame) and feed them to ffmpeg as a second input with an explicit timestamp file (concat demuxer with `duration` lines), composite with `overlay`. For HDR, convert the overlay first: `zscale=tin=iec61966-2-1:pin=bt709:min=gbr:t=arib-std-b67:p=bt2020:m=bt2020nc`, composite in `yuv420p10le`. Encode `libx265 -crf 18 -tag:v hvc1` (use `hevc_videotoolbox -q:v 65` when available on the Mac), copy audio, set the color tags from `ClipInfo`, no rotation tag.
- [ ] **Step 4:** run → PASS.
- [ ] **Step 5:** Commit `"export render"`.

### Task 8: Server

**Files:** Create `shottracer/jobs.py`, `server.py`, `tests/test_server.py`

**Interfaces:**
- Consumes: everything above
- Produces HTTP API (JSON):
  - `POST /api/clips` (multipart `file`, streamed to `uploads/<id>/source.*`, max 2 GB) → `{id, info}`; also makes `uploads/<id>/preview.mp4` (H.264 SDR, long edge 1080) for phone playback
  - `GET /api/clips/{id}/preview.mp4`
  - `POST /api/clips/{id}/track` `{t, x, y}` → `ShotPath` JSON (also saved as `path.json`)
  - `PUT /api/clips/{id}/path` `ShotPath` JSON → saved (trim and style edits)
  - `POST /api/clips/{id}/export` → `{job}`; `GET /api/jobs/{job}` → `{state: "running"|"done"|"error", progress, error?}`; `GET /api/clips/{id}/export.mp4`
  - `GET /` → `web/index.html`

- [ ] **Step 1: Write failing tests** with FastAPI `TestClient`: upload `sdr_clip` → 200 with `info.width`; track with the truth seed → path with points; PUT edited style → GET reflects it; export → job reaches `done` and the MP4 downloads; unknown clip id → 404; upload of a non-video file → 400 with `"not a video"`.
- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3: Implement**; jobs run in a `ThreadPoolExecutor(max_workers=1)`.
- [ ] **Step 4:** run → PASS.
- [ ] **Step 5:** Commit `"server API"`.

### Task 9: Phone page

**Files:** Create `web/index.html`

**Interfaces:**
- Consumes: Task 8 API

- [ ] **Step 1: Build the page**: file picker (`accept="video/*"`) → upload with progress → video player on `preview.mp4` with a scrub bar and frame-step buttons (±1 frame) → "Tap the ball at release" overlay; tap sends `{t: video.currentTime, x, y}` normalized to the video's displayed box → tracer preview drawn on a canvas over the video, synced to `currentTime` (same rules as `draw_frame`) → controls: style (Broadcast / Glow), color swatches, trim start/end handles on the scrub bar, "Re-tap" → "Export" with progress → "Download" link. Dark UI, large touch targets, works one-handed on iPhone Safari.
- [ ] **Step 2: Verify** in the built-in browser at mobile size against `sdr_clip`: upload, tap, preview visible and on the ball, export downloads. Screenshot each state.
- [ ] **Step 3:** Commit `"phone page"`.

### Task 10: Run on the Mac and check real clips

**Files:** Create `run.sh`, `scripts/try_sample.py`, update `README.md`

- [ ] **Step 1:** `scripts/try_sample.py <clip> <t> <x> <y>` runs probe → track → fit → export and writes `exports/<name>-traced.mp4` plus a contact sheet of 12 frames with the path drawn. Seeds for the samples (fill in after scrubbing them): hoop-01 release ≈ 8.0 s; hoop-02 first machine-rep shot ≈ 30 s.
- [ ] **Step 2:** Run it on both samples. Pass = tracer on the ball in every contact-sheet frame where the ball is visible, export plays in QuickTime with HDR intact (hoop-01) and upright.
- [ ] **Step 3:** If tracking fails on hoop-01 (tiny ball in glare), tune `BlobDetector` thresholds on that clip first; if that isn't enough, stop and report back with the contact sheet — the next step would be a YOLO "sports ball" detector behind the same `Detector` protocol, which is a plan change.
- [ ] **Step 4:** `run.sh` starts uvicorn on 7790 and 7791 (generates `certs/` with openssl on first run). README: how to start it and open it from the phone.
- [ ] **Step 5:** Commit `"run script + real-clip check"`; update the board card (move to Testing).
