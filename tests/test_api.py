from fastapi.testclient import TestClient

from broker.api import create_app
from conftest import calm_provider


def make_client(tmp_path, name="api.db"):
    return TestClient(create_app(tmp_path / name, provider=calm_provider()))


def test_full_flow(tmp_path):
    c = make_client(tmp_path)
    r = c.post("/jobs", json={"team": "vision", "gpus": 2, "estimated_minutes": 30},
               headers={"Idempotency-Key": "abc"})
    assert r.status_code == 201
    job = r.json()
    assert job["status"] == "queued"

    again = c.post("/jobs", json={"team": "vision", "gpus": 2, "estimated_minutes": 30},
                   headers={"Idempotency-Key": "abc"})
    assert again.status_code == 200 and again.json()["id"] == job["id"]

    assert len(c.get("/queue").json()) == 1
    assert c.get("/nodes").json()[0]["state"] == "launching"

    c.post("/clock/advance", json={"minutes": 5})
    assert c.get(f"/jobs/{job['id']}").json()["status"] == "running"

    c.post("/clock/advance", json={"minutes": 30})
    assert c.get(f"/jobs/{job['id']}").json()["status"] == "succeeded"

    cost = c.get("/cost").json()
    assert cost["teams"]["vision"]["gpu_hours"] == 1.0


def test_errors(tmp_path):
    c = make_client(tmp_path)
    assert c.get("/jobs/nope").status_code == 404
    assert c.post("/jobs", json={"team": "v", "gpus": 3, "estimated_minutes": 30}).status_code == 422
    j = c.post("/jobs", json={"team": "v", "gpus": 1, "estimated_minutes": 30, "client_key": "k"}).json()
    conflict = c.post("/jobs", json={"team": "v", "gpus": 8, "estimated_minutes": 30, "client_key": "k"})
    assert conflict.status_code == 409
    assert c.post(f"/jobs/{j['id']}/cancel").status_code == 200
    assert c.post(f"/jobs/{j['id']}/cancel").status_code == 409


def test_state_survives_app_restart(tmp_path):
    c = make_client(tmp_path, "r.db")
    j = c.post("/jobs", json={"team": "nlp", "gpus": 1, "estimated_minutes": 60}).json()
    c.post("/clock/advance", json={"minutes": 10})
    c2 = TestClient(create_app(tmp_path / "r.db"))   # new process, same database
    assert c2.get("/clock").json()["now_minutes"] == 10
    assert c2.get(f"/jobs/{j['id']}").json()["status"] == "running"


def test_failure_search_endpoint(tmp_path):
    c = make_client(tmp_path)
    r = c.post("/failures/search", json={"text": "disk is full while saving checkpoint", "k": 3}).json()
    assert len(r["results"]) == 3
    assert all(x["resolution"].startswith("Scratch disk full") for x in r["results"])
    none = c.post("/failures/search", json={"text": "how do I reset my password"}).json()
    assert none["results"] == [] and none["message"]
