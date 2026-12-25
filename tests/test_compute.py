"""Both backends run for real here: actual processes and the actual pod agent, with a stand-in worker script."""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from conftest import make_dataset, make_run

import studio.worker
from studio import datasets, db, jobs, paths, training
from studio.compute import local, runpod
from studio.errors import Cancelled, StudioError

AGENT = Path(studio.worker.__file__).parent / "agent.py"
WORKER = """
import json, os, sys, time
job = json.load(open("job.json"))
def emit(**e):
    open("events.jsonl", "a").write(json.dumps({"ts": time.time(), **e}) + "\\n")
emit(type="stage", stage="training", total_steps=2)
for i in (1, 2):
    emit(type="metric", step=i, total_steps=2, epoch=i / 2, values={"loss": 1 / i})
if job.get("behave") == "crash":
    print("something broke"); sys.exit(3)
if job.get("behave") == "hang":
    time.sleep(60)
os.makedirs("adapter")
open("adapter/weights.bin", "wb").write(os.urandom(3_000_000))
with open("outputs.jsonl", "w") as f:
    for line in open("prompts.jsonl"):
        f.write(json.dumps({"id": json.loads(line)["id"], "which": "tuned", "text": "t", "cut_off": False}) + "\\n")
json.dump({"state": "finished", "error": None}, open("status.json", "w"))
"""


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(training, "POLL_SECONDS", 0.05)
    monkeypatch.setattr(runpod, "CHUNK", 1_000_000)
    real = training.prepare

    def prepare(run):
        folder = real(run)
        (folder / "train.py").write_text(WORKER)
        (folder / "requirements.txt").unlink(missing_ok=True)
        return folder

    monkeypatch.setattr(training, "prepare", prepare)


@pytest.fixture
def run(project):
    make_dataset()
    datasets.split("d1", 0.25, 0.25)

    def make(**params):
        return make_run(
            compute={"kind": "runpod", "gpu_id": "G", "cloud": "SECURE", "max_hours": 2, "disk_gb": 50}, **params
        )

    return make


def check_results(ctx):
    assert db.scalar("SELECT COUNT(*) FROM outputs") == 20
    assert (training.adapter_dir("r1") / "weights.bin").stat().st_size == 3_000_000
    assert [e["data"]["step"] for e in db.all("SELECT * FROM events WHERE type = 'metric'")] == [1, 2]


@pytest.fixture
def here(monkeypatch):
    monkeypatch.setattr(local, "env_ready", lambda: True)
    monkeypatch.setattr(paths, "train_python", lambda: Path(sys.executable))
    return local.LocalBackend()


def test_local_run(ctx, run, here):
    run()
    training.run_job("r1", backend=here)(ctx)
    check_results(ctx)


def test_local_crash_shows_the_log(ctx, run, here):
    run(behave="crash")
    with pytest.raises(StudioError, match="something broke"):
        training.run_job("r1", backend=here)(ctx)


def wait_for(check):
    for _ in range(200):
        if check():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


def test_local_cancel_stops_the_process(run, here):
    run(behave="hang")
    job = jobs.start("train", "p1", "r1", training.run_job("r1", backend=here))
    wait_for(lambda: db.scalar("SELECT COUNT(*) FROM events WHERE type = 'metric'") == 2)
    handle = db.one("SELECT handle FROM jobs")["handle"]
    jobs.cancel(job["id"])
    wait_for(lambda: db.one("SELECT status FROM jobs")["status"] == "cancelled")
    assert here._process(handle) is None


def test_local_run_survives_a_restart(ctx, run, here, monkeypatch):
    run()
    folder = training.prepare(db.one("SELECT * FROM runs"))
    handle = {}
    here.launch(ctx, folder, {}, handle)
    db.execute("UPDATE jobs SET kind = 'train', ref_id = 'r1'")
    monkeypatch.setattr(training.compute, "get", lambda kind: here)
    training.recover()
    wait_for(lambda: db.one("SELECT status FROM jobs")["status"] == "finished")
    check_results(ctx)


class FakeRunPod:
    """The account side: 'renting' a pod starts the real agent on a local port."""

    def __init__(self, tmp_path):
        self.root, self.pods, self.deleted, self.bodies = tmp_path / "pod", {}, [], []
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]

    def create(self, body, key):
        self.bodies.append(body)
        env = {**os.environ, **body["env"], "AGENT_PORT": str(self.port), "AGENT_ROOT": str(self.root)}
        self.pods["pod1"] = subprocess.Popen([sys.executable, str(AGENT)], env=env)
        return {"id": "pod1", "cost": 0.5}

    def get(self, pod_id):
        return {"status": "RUNNING"} if pod_id in self.pods else None

    def find(self, name):
        return [{"id": i} for i in self.pods]

    def delete(self, pod_id):
        self.deleted.append(pod_id)
        if proc := self.pods.pop(pod_id, None):
            proc.kill()
            proc.wait()

    def backend(self):
        return runpod.RunPodBackend(self, url=lambda _: f"http://127.0.0.1:{self.port}", wait=0.1)


@pytest.fixture
def cloud(tmp_path):
    fake = FakeRunPod(tmp_path)
    yield fake
    for p in list(fake.pods):
        fake.delete(p)


def test_runpod_run_end_to_end(ctx, run, cloud):
    run()
    training.run_job("r1", backend=cloud.backend())(ctx)
    check_results(ctx)
    remote, home = cloud.root / "adapter/weights.bin", training.adapter_dir("r1") / "weights.bin"
    assert remote.read_bytes() == home.read_bytes()
    assert cloud.deleted == ["pod1"]
    handle = db.one("SELECT * FROM jobs")["handle"]
    assert handle["open"] is False
    assert "token" not in json.dumps(jobs.public(db.one("SELECT * FROM jobs")))


def test_runpod_run_survives_a_restart(ctx, run, cloud):
    run()
    folder = training.prepare(db.one("SELECT * FROM runs"))
    handle = {}
    cloud.backend().launch(ctx, folder, db.one("SELECT * FROM runs")["compute"], handle)
    saved = db.one("SELECT * FROM jobs")["handle"]  # all a restarted app has to go on
    again = cloud.backend()
    assert again.can_resume(saved)
    training.run_job("r1", resume_handle=saved, backend=again)(ctx)
    check_results(ctx)
    assert len(cloud.bodies) == 1 and cloud.deleted == ["pod1"]


@pytest.mark.parametrize("behave", ["crash", "hang"])
def test_runpod_pod_is_deleted_whatever_happens(ctx, run, cloud, behave):
    run(behave=behave)
    if behave == "hang":
        real = training._ingest_events

        def stop_soon(c, folder, handle):
            real(c, folder, handle)
            if db.scalar("SELECT COUNT(*) FROM events WHERE type='metric'"):
                c.cancel()

        training._ingest_events, restore = stop_soon, real
    try:
        with pytest.raises((StudioError, Cancelled)):
            training.run_job("r1", backend=cloud.backend())(ctx)
    finally:
        if behave == "hang":
            training._ingest_events = restore
    assert cloud.deleted == ["pod1"]


def test_failed_shutdown_is_reported_and_retried(ctx, run, cloud, monkeypatch):
    run()
    backend = cloud.backend()
    real_delete, cloud.delete = cloud.delete, lambda _: (_ for _ in ()).throw(runpod.RunPodError("down"))
    training.run_job("r1", backend=backend)(ctx)
    assert "may still be charging" in db.one("SELECT data FROM events WHERE type = 'warning'")["data"]["message"]
    db.execute("UPDATE jobs SET kind = 'train', status = 'finished'")
    cloud.delete = real_delete
    monkeypatch.setattr(training.compute, "get", lambda kind: backend)
    training.recover()
    assert cloud.deleted == ["pod1"] and db.one("SELECT handle FROM jobs")["handle"]["open"] is False


def test_agent_refuses_strangers_and_escapes(cloud):
    body = runpod.pod_body("n", {"gpu_id": "G", "cloud": "SECURE", "max_hours": 1, "disk_gb": 50}, "secret")
    cloud.create(body, "k")
    url = f"http://127.0.0.1:{cloud.port}"
    wait_for(lambda: not isinstance(_try(url), Exception))
    assert httpx.get(f"{url}/status").status_code == 401
    good = {"Authorization": "Bearer secret"}
    assert httpx.get(f"{url}/files/..%2F..%2Fetc/passwd", headers=good).status_code == 400
    assert httpx.put(f"{url}/files/a.txt", content=b"x").status_code == 401


def _try(url):
    try:
        return httpx.get(f"{url}/status")
    except httpx.HTTPError as exc:
        return exc


def test_runpod_client_retries_and_explains():
    replies = [
        httpx.Response(429, headers={"Retry-After": "0"}),
        httpx.Response(
            200,
            json={
                "gpus": [
                    {
                        "id": "B",
                        "name": "B",
                        "memory": 24,
                        "manufacturer": "NVIDIA",
                        "secure": True,
                        "community": False,
                        "price": {"secure": 0.7, "community": 0.3},
                    },
                    {
                        "id": "A",
                        "name": "A",
                        "memory": 16,
                        "manufacturer": "NVIDIA",
                        "secure": True,
                        "community": True,
                        "price": {"secure": 0.4, "community": 0.2},
                        "availability": "HIGH",
                    },
                    {
                        "id": "C",
                        "name": "C",
                        "memory": 99,
                        "manufacturer": "AMD",
                        "secure": True,
                        "price": {"secure": 1},
                    },
                ]
            },
        ),
    ]
    client = runpod.Client("k", httpx.MockTransport(lambda r: replies.pop(0)))
    gpus = client.gpus()
    assert [g["id"] for g in gpus] == ["A", "B"] and gpus[1]["prices"] == {"SECURE": 0.7}
    refused = runpod.Client("k", httpx.MockTransport(lambda r: httpx.Response(422, json={"detail": "no stock"})))
    with pytest.raises(StudioError, match="no stock"):
        refused.create({}, "k")
