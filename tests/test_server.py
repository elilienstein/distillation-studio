import stat

import pytest
from fastapi.testclient import TestClient

from studio import config, db, server


@pytest.fixture
def app():
    return server.create_app("tok")


@pytest.fixture
def client(app):
    with TestClient(app, base_url="http://localhost:8765", headers={"X-Studio": "1"}) as c:
        assert c.get("/?token=tok", follow_redirects=False).status_code == 303
        yield c


def test_outsiders_are_kept_out(app, client):
    stranger = TestClient(app, base_url="http://localhost:8765")
    assert stranger.get("/api/projects").status_code == 401
    assert stranger.get("/?token=wrong").status_code == 401
    assert client.get("/api/projects", headers={"Host": "evil.example"}).status_code == 403
    assert client.post("/api/projects", json={}, headers={"X-Studio": ""}).status_code == 403


def test_secrets_are_private_and_never_returned(client, studio_home):
    client.put("/api/settings/secrets/runpod", json={"value": "rp-secret"})
    body = client.get("/api/settings").text
    assert "rp-secret" not in body and '"runpod":"saved"' in body
    assert stat.S_IMODE((studio_home / "secrets.json").stat().st_mode) == 0o600
    client.put("/api/settings/secrets/runpod", json={"value": ""})
    assert config.get_secret("runpod") is None


def test_import_split_and_browse(client):
    rubric = [{"name": "Accuracy", "description": "x"}]
    pid = client.post("/api/projects", json={"name": "P", "rubric": rubric}).json()["id"]
    csv = "prompt,response\n" + "\n".join(f"q{i},a{i}" for i in range(30))
    up = client.post("/api/uploads", files={"file": ("d.csv", csv)}).json()
    d = client.post(
        f"/api/projects/{pid}/datasets/import", json={"name": "D", "upload_id": up["upload_id"], **up["guess"]}
    ).json()
    d = client.post(f"/api/datasets/{d['id']}/split", json={"preference": 0.2, "test": 0.2}).json()
    assert d["counts"]["train"] == 18
    assert client.get(f"/api/datasets/{d['id']}/examples?q=q1&split=train").json()["total"] > 0
    assert client.get(f"/api/datasets/{d['id']}/examples?q=%25").json()["total"] == 0
    assert len(client.get(f"/api/datasets/{d['id']}/download").text.splitlines()) == 30
    run = {
        "name": "r",
        "dataset_id": d["id"],
        "method": "sft",
        "base_model": "a/b",
        "params": {"epochs": 1, "learning_rate": 1e-4},
        "compute": {"kind": "runpod", "gpu_id": "G"},
    }
    res = client.post(f"/api/projects/{pid}/runs", json=run)
    assert res.status_code == 400 and "RunPod API key" in res.json()["error"]
    assert db.scalar("SELECT COUNT(*) FROM runs") == 0


def test_errors_are_readable(client):
    res = client.post("/api/projects", json={"name": "", "rubric": []})
    assert res.status_code == 422 and res.json()["error"].startswith("Name")
    assert client.get("/api/projects/none").json()["error"] == "That item no longer exists."
    assert client.get("/api/nope").status_code == 404


def test_renting_needs_an_agreed_price(client, monkeypatch):
    class Prices:
        def gpus(self):
            return [{"id": "G", "prices": {"SECURE": 0.5}}]

    monkeypatch.setattr(server, "RunPodClient", Prices)
    config.set_secret("runpod", "k")
    pid = client.post("/api/projects", json={"name": "P", "rubric": [{"name": "A"}]}).json()["id"]

    def start(**over):
        compute = {"kind": "runpod", "gpu_id": over.pop("gpu", "G"), "max_hours": 2}
        body = {"name": "r", "dataset_id": "none", "method": "sft", "compute": compute, **over}
        body["params"] = {"epochs": 1, "learning_rate": 1e-4}
        return client.post(f"/api/projects/{pid}/runs", json=body).json()["error"]

    assert "Confirm the maximum cost" in start()
    assert "more than you were shown" in start(max_cost=0.5)
    assert "no longer offered" in start(max_cost=9, gpu="X")
    assert start(max_cost=1.0) == "Choose a dataset."  # price accepted, next check reached
