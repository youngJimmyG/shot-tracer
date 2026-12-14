"""Shot Tracer web server: upload a clip, find the shots, preview, export."""
import json
import os
import re
import shutil
import uuid
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from shottracer.autoshot import shot_stats, snap_to_rim, trace_shot
from shottracer.ball_model import scan, yolo_model
from shottracer.jobs import Jobs
from shottracer.path import (ClipShots, ShotEntry, Style, clip_shots_from_dict, clip_shots_to_dict,
                             load_clip_shots, save_clip_shots)
from shottracer.shots import link_flights, pick_shots
from shottracer.preview import make_preview
from shottracer.probe import NotAVideo, probe
from shottracer.render import export

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SHOTTRACER_DATA", ROOT / "uploads"))
DATA.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD = 2 * 1024 ** 3
CHUNK = 4 * 1024 * 1024

app = FastAPI(title="Shot Tracer")
jobs = Jobs()


def _dir(cid: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{12}", cid or "") or not (DATA / cid).is_dir():
        raise HTTPException(404, "clip not found")
    return DATA / cid


def _source(d: Path) -> Path:
    return next(d.glob("source.*"))


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html", media_type="text/html")


@app.post("/api/clips")
async def upload(file: UploadFile):
    cid = uuid.uuid4().hex[:12]
    d = DATA / cid
    d.mkdir(parents=True)
    ext = (Path(file.filename or "").suffix or ".mov").lower()[:6]
    src = d / f"source{ext}"
    size = 0
    try:
        with open(src, "wb") as fh:
            while chunk := await file.read(CHUNK):
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, "clip is larger than 2 GB")
                fh.write(chunk)
        try:
            info = probe(str(src))
        except NotAVideo:
            raise HTTPException(400, "not a video")
        make_preview(info, str(d / "preview.mp4"))
    except HTTPException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    (d / "info.json").write_text(json.dumps(asdict(info)))
    return {"id": cid, "info": asdict(info)}


@app.get("/api/clips/{cid}/preview.mp4")
def preview(cid: str):
    return FileResponse(_dir(cid) / "preview.mp4", media_type="video/mp4")


_model = None


def get_model():
    """The ball detector, loaded once (tests replace this)."""
    global _model
    if _model is None:
        _model = yolo_model()
    return _model


_pose = None


def get_pose_model():
    """The body-pose model for the shooter's feet, loaded once (tests replace this).
    None if it can't be loaded: the shots still get traced, without jump and distance."""
    global _pose
    if _pose is None:
        try:
            from shottracer.shooter import yolo_pose_model
            _pose = yolo_pose_model()
        except Exception:                    # noqa: BLE001
            return None
    return _pose


@app.post("/api/clips/{cid}/scan")
def do_scan(cid: str):
    d = _dir(cid)
    info = probe(str(_source(d)))
    model = get_model()
    pose = get_pose_model()

    def run(progress):
        frames = scan(info, model, progress=lambda f: progress(0.8 * f))
        flights = pick_shots(link_flights(frames))
        prev = load_clip_shots(d / "shots.json") if (d / "shots.json").exists() else None
        old = prev.style if prev else Style()
        traced = []
        for i, fl in enumerate(flights):
            traced.append(trace_shot(info, fl))
            progress(0.8 + 0.08 * (i + 1) / max(1, len(flights)))
        traced = snap_to_rim(traced)                   # a tracer that ran past the rim stops there
        entries = []
        for i, (fl, p) in enumerate(zip(flights, traced)):
            if p.points:
                entries.append(ShotEntry(p, True, shot_stats(info, fl, p, pose, frames)))
            progress(0.88 + 0.12 * (i + 1) / max(1, len(flights)))
        save_clip_shots(ClipShots(entries, old, show_stats=prev.show_stats if prev else True), d / "shots.json")
    return {"job": jobs.submit(run)}


@app.get("/api/clips/{cid}/shots")
def get_shots(cid: str):
    f = _dir(cid) / "shots.json"
    if not f.exists():
        raise HTTPException(404, "not scanned yet")
    return clip_shots_to_dict(load_clip_shots(f))


@app.put("/api/clips/{cid}/shots")
async def put_shots(cid: str, request: Request):
    d = _dir(cid)
    try:
        c = clip_shots_from_dict(await request.json())
    except (KeyError, TypeError, ValueError):
        raise HTTPException(400, "bad shots")
    save_clip_shots(c, d / "shots.json")
    return clip_shots_to_dict(c)


@app.post("/api/clips/{cid}/export")
def do_export(cid: str):
    d = _dir(cid)
    f = d / "shots.json"
    clip = load_clip_shots(f) if f.exists() else None
    if clip is None or not any(e.enabled for e in clip.shots):
        raise HTTPException(409, "No shots to trace in this clip.")
    info = probe(str(_source(d)))
    (d / "export.mp4").unlink(missing_ok=True)
    tmp = d / "export.part.mp4"

    def run(progress):
        export(info, clip, str(tmp), progress)
        tmp.replace(d / "export.mp4")
    return {"job": jobs.submit(run)}


@app.get("/api/jobs/{jid}")
def job(jid: str):
    s = jobs.get(jid)
    if not s:
        raise HTTPException(404, "job not found")
    return s


@app.get("/api/clips/{cid}/export.mp4")
def download(cid: str):
    f = _dir(cid) / "export.mp4"
    if not f.exists():
        raise HTTPException(404, "not exported yet")
    return FileResponse(f, media_type="video/mp4", filename=f"shot-tracer-{cid}.mp4")
