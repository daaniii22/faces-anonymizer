"""Prueba extremo a extremo de la API con el generador falso (sin Stable Diffusion)"""
import os
import time
from pathlib import Path

os.environ["ANON_DUMMY"] = "true"

import pytest
from fastapi.testclient import TestClient

PHOTOS = Path(__file__).resolve().parents[3] / "group_photos"


@pytest.fixture(scope="module")
def client():
    from anon_api.main import app, engine
    with TestClient(app) as c:
        for _ in range(600):
            if engine.anonymizer or engine.load_error:
                break
            time.sleep(0.5)
        assert engine.anonymizer, engine.load_error
        yield c


def _photo():
    return next(p for p in sorted(PHOTOS.iterdir()) if p.suffix.lower() in (".png", ".jpg", ".jpeg"))


@pytest.mark.parametrize("method", ["generativo", "modelo1", "comparar", "emborronado"])
def test_detect_and_anonymize(client, method):
    p = _photo()
    r = client.post("/api/detect", files={"image": (p.name, p.read_bytes())})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["faces"], "no se detectaron caras"
    assert client.get(f"/api/sessions/{d['session_id']}/image").status_code == 200

    body = {"session_id": d["session_id"], "method": method,
            "faces": [{"index": 0, "age": 30, "sex": "F", "extra": "curly hair"}]}
    r = client.post("/api/jobs", json=body)
    assert r.status_code == 202, r.text
    jid = r.json()["id"]
    for _ in range(300):
        j = client.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.2)
    assert j["status"] == "done", j["error"]
    n = len(j["variants"])
    assert j["done"] == n and len(j["report"]) == n
    for v in j["variants"]:
        img = client.get(f"/api/jobs/{jid}/image", params={"variant": v})
        assert img.headers["content-type"] == "image/png" and img.content[:4] == b"\x89PNG"
    if method == "comparar":
        assert j["variants"] == ["modelo1", "generativo"]
        assert all(r.get("similitud_final") is not None for r in j["report"])


def test_unknown_session(client):
    r = client.post("/api/jobs", json={"session_id": "x", "faces": [{"index": 0}]})
    assert r.status_code == 404
