import time

import pytest
from fastapi.testclient import TestClient

from helpers import orange_center


def fake_model(img):
    c = orange_center(img)
    if c is None:
        return []
    h, w = img.shape[:2]
    return [(c[0] * w, c[1] * h, 20.0, 0.9)]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("SHOTTRACER_DATA", str(tmp_path))
    import importlib
    import server
    importlib.reload(server)
    monkeypatch.setattr(server, "get_model", lambda: fake_model)
    return TestClient(server.app)


def _upload(client, path):
    with open(path, "rb") as fh:
        return client.post("/api/clips", files={"file": ("clip.mov", fh, "video/quicktime")})


def _wait(client, job):
    for _ in range(240):
        st = client.get(f"/api/jobs/{job}").json()
        if st["state"] != "running":
            return st
        time.sleep(0.25)
    return st


def _scanned(client, clip):
    cid = _upload(client, clip.path).json()["id"]
    st = _wait(client, client.post(f"/api/clips/{cid}/scan").json()["job"])
    assert st["state"] == "done", st
    return cid


def test_upload_returns_info_and_preview(client, sdr_clip):
    r = _upload(client, sdr_clip.path)
    assert r.status_code == 200
    body = r.json()
    assert body["info"]["width"] == 360 and body["info"]["height"] == 640
    p = client.get(f"/api/clips/{body['id']}/preview.mp4")
    assert p.status_code == 200 and len(p.content) > 1000


def test_scan_finds_the_shot(client, sdr_clip):
    cid = _scanned(client, sdr_clip)
    shots = client.get(f"/api/clips/{cid}/shots").json()
    assert shots["version"] == 2 and len(shots["shots"]) == 1
    p = shots["shots"][0]["path"]
    assert p["start_t"] <= 0.55 and p["end_t"] >= 1.9


def test_shots_before_scan_is_404(client, sdr_clip):
    cid = _upload(client, sdr_clip.path).json()["id"]
    assert client.get(f"/api/clips/{cid}/shots").status_code == 404


def test_clip_with_no_shots_reports_zero(client, sdr_clip, monkeypatch):
    import server
    monkeypatch.setattr(server, "get_model", lambda: (lambda img: []))
    cid = _scanned(client, sdr_clip)
    assert client.get(f"/api/clips/{cid}/shots").json()["shots"] == []
    r = client.post(f"/api/clips/{cid}/export")
    assert r.status_code == 409 and "no shots" in r.json()["detail"].lower()


def test_put_shots_saves_style_and_toggles(client, sdr_clip):
    cid = _scanned(client, sdr_clip)
    shots = client.get(f"/api/clips/{cid}/shots").json()
    shots["style"]["hold"] = 2.0
    shots["shots"][0]["enabled"] = False
    assert client.put(f"/api/clips/{cid}/shots", json=shots).status_code == 200
    again = client.get(f"/api/clips/{cid}/shots").json()
    assert again["style"]["hold"] == 2.0 and again["shots"][0]["enabled"] is False
    assert client.post(f"/api/clips/{cid}/export").status_code == 409


def test_export_job_finishes_and_downloads(client, sdr_clip):
    cid = _scanned(client, sdr_clip)
    st = _wait(client, client.post(f"/api/clips/{cid}/export").json()["job"])
    assert st["state"] == "done", st
    d = client.get(f"/api/clips/{cid}/export.mp4")
    assert d.status_code == 200 and d.content[4:8] == b"ftyp"
    assert "attachment" in d.headers.get("content-disposition", "")


def test_unknown_clip_is_404(client):
    assert client.post("/api/clips/nope/scan").status_code == 404
    assert client.get("/api/clips/nope/preview.mp4").status_code == 404


def test_upload_of_non_video_is_400(client, tmp_path):
    f = tmp_path / "x.mov"
    f.write_bytes(b"hello this is not a video")
    r = _upload(client, f)
    assert r.status_code == 400 and "not a video" in r.json()["detail"]


def test_index_page_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "<html" in r.text.lower()
