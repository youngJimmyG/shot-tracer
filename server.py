"""Shot Tracer web server: upload a clip, tap the ball, preview, export."""
import json
import os
import re
import shutil
import uuid
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from shottracer.arc import fit_path
from shottracer.jobs import Jobs
from shottracer.path import ClipShots, ShotEntry, load_path, path_from_dict, path_to_dict, save_path
from shottracer.preview import make_preview
from shottracer.probe import NotAVideo, probe
from shottracer.render import export
from shottracer.track import track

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


@app.post("/api/clips/{cid}/track")
async def do_track(cid: str, request: Request):
    d = _dir(cid)
    body = await request.json()
    info = probe(str(_source(d)))
    obs = track(info, float(body["t"]), (float(body["x"]), float(body["y"])))
    path = fit_path(obs, fps=info.avg_fps or 30)
    if not path.points:
        raise HTTPException(422, "Couldn't find a ball there. Scrub to the release and tap right on the ball.")
    if (d / "path.json").exists():     # keep the style Michael already picked
        path.style = load_path(d / "path.json").style
    save_path(path, d / "path.json")
    return path_to_dict(path)


@app.get("/api/clips/{cid}/path")
def get_path(cid: str):
    f = _dir(cid) / "path.json"
    if not f.exists():
        raise HTTPException(404, "no path yet")
    return path_to_dict(load_path(f))


@app.put("/api/clips/{cid}/path")
async def put_path(cid: str, request: Request):
    d = _dir(cid)
    try:
        path = path_from_dict(await request.json())
    except (KeyError, TypeError, ValueError):
        raise HTTPException(400, "bad path")
    save_path(path, d / "path.json")
    return path_to_dict(path)


@app.post("/api/clips/{cid}/export")
def do_export(cid: str):
    d = _dir(cid)
    if not (d / "path.json").exists():
        raise HTTPException(409, "tap the ball first")
    info = probe(str(_source(d)))
    path = load_path(d / "path.json")
    (d / "export.mp4").unlink(missing_ok=True)
    tmp = d / "export.part.mp4"
    def run(progress):
        export(info, ClipShots([ShotEntry(path)], path.style), str(tmp), progress)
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
