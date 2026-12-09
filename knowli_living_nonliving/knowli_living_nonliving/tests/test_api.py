"""Run:  pytest -q      (needs httpx:  pip install -r requirements-dev.txt)"""
import pytest

from knowli import config

pytestmark = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="run train.py first")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    import server
    return TestClient(server.app)


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_post(client):
    r = client.post("/api/predict", json={"name": "Elephant"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "Living" and body["is_living"] is True
    assert set(body["clues"]) == {"grows", "needs_food", "needs_water", "breathes"}


def test_predict_get(client):
    r = client.get("/api/predict", params={"name": "Stone"})
    assert r.status_code == 200 and r.json()["label"] == "Non-living"


def test_batch(client):
    r = client.post("/api/predict/batch", json={"names": ["Dog", "Chair"]})
    assert r.status_code == 200
    assert [x["label"] for x in r.json()["results"]] == ["Living", "Non-living"]


def test_validation_errors(client):
    assert client.post("/api/predict", json={"name": "   "}).status_code == 422
    assert client.post("/api/predict", json={}).status_code == 422
    assert client.post("/api/predict/batch", json={"names": []}).status_code == 422
