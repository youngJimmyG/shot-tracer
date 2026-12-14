import time

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("SHOTTRACER_DATA", str(tmp_path))
    import importlib
    import server
    importlib.reload(server)
    return TestClient(server.app)


def _upload(client, path):
    with open(path, "rb") as fh:
        return client.post("/api/clips", files={"file": ("clip.mov", fh, "video/quicktime")})


def test_upload_returns_info_and_preview(client, sdr_clip):
    r = _upload(client, sdr_clip.path)
    assert r.status_code == 200
    body = r.json()
    assert body["info"]["width"] == 360 and body["info"]["height"] == 640
    p = client.get(f"/api/clips/{body['id']}/preview.mp4")
    assert p.status_code == 200 and len(p.content) > 1000


def test_track_returns_path(client, sdr_clip):
    cid = _upload(client, sdr_clip.path).json()["id"]
    x, y = sdr_clip.truth_at(0.6)
    r = client.post(f"/api/clips/{cid}/track", json={"t": 0.6, "x": x, "y": y})
    assert r.status_code == 200
    assert len(r.json()["points"]) > 20


def test_track_on_empty_spot_says_so(client, sdr_clip):
    cid = _upload(client, sdr_clip.path).json()["id"]
    r = client.post(f"/api/clips/{cid}/track", json={"t": 0.6, "x": 0.9, "y": 0.1})
    assert r.status_code == 422 and "ball" in r.json()["detail"].lower()


def test_put_path_saves_style(client, sdr_clip):
    cid = _upload(client, sdr_clip.path).json()["id"]
    x, y = sdr_clip.truth_at(0.6)
    path = client.post(f"/api/clips/{cid}/track", json={"t": 0.6, "x": x, "y": y}).json()
    path["style"]["name"] = "glow"
    assert client.put(f"/api/clips/{cid}/path", json=path).status_code == 200
    assert client.get(f"/api/clips/{cid}/path").json()["style"]["name"] == "glow"


def test_export_job_finishes_and_downloads(client, sdr_clip):
    cid = _upload(client, sdr_clip.path).json()["id"]
    x, y = sdr_clip.truth_at(0.6)
    client.post(f"/api/clips/{cid}/track", json={"t": 0.6, "x": x, "y": y})
    job = client.post(f"/api/clips/{cid}/export").json()["job"]
    for _ in range(120):
        st = client.get(f"/api/jobs/{job}").json()
        if st["state"] != "running":
            break
        time.sleep(0.25)
    assert st["state"] == "done", st
    d = client.get(f"/api/clips/{cid}/export.mp4")
    assert d.status_code == 200 and d.content[4:8] == b"ftyp"
    assert "attachment" in d.headers.get("content-disposition", "")


def test_export_without_path_is_rejected(client, sdr_clip):
    cid = _upload(client, sdr_clip.path).json()["id"]
    assert client.post(f"/api/clips/{cid}/export").status_code == 409


def test_unknown_clip_is_404(client):
    assert client.post("/api/clips/nope/track", json={"t": 0, "x": 0, "y": 0}).status_code == 404
    assert client.get("/api/clips/nope/preview.mp4").status_code == 404


def test_upload_of_non_video_is_400(client, tmp_path):
    f = tmp_path / "x.mov"
    f.write_bytes(b"hello this is not a video")
    r = _upload(client, f)
    assert r.status_code == 400 and "not a video" in r.json()["detail"]


def test_index_page_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "<html" in r.text.lower()
