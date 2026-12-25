"""Training on a rented RunPod GPU.

The pod starts our small HTTP agent, which receives the job over RunPod's HTTPS proxy, so no SSH keys
or cloud storage are involved. Money safeguards, in order: the pod is deleted when the job ends for any
reason; unfinished deletions are retried when the studio starts; a pod that never receives its job shuts
itself down; and RunPod itself stops the pod at the time limit even if this computer is off.
"""

import base64
import json
import secrets
import time
from datetime import UTC, datetime, timedelta
from importlib import resources
from pathlib import Path
from urllib.parse import quote

import httpx

from .. import config
from ..errors import StudioError
from .base import Poll

API = "https://api.runpod.io/v2"
IMAGE = "runpod/pytorch:3.1.1-cu1290-torch2121-ubuntu2404"
CUDA = "12.9"
AGENT_PORT = 8000
CHUNK = 8 * 1024 * 1024
START_TIMEOUT = 20 * 60
LOST_AFTER = 10 * 60
CONSOLE = "https://console.runpod.io/pods"


class RunPodError(StudioError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


class Client:
    def __init__(self, key: str | None = None, transport=None):
        key = key or config.get_secret("runpod")
        if not key:
            raise RunPodError("Add a RunPod API key in Settings first.")
        self.http = httpx.Client(
            base_url=API, headers={"Authorization": f"Bearer {key}"}, timeout=60, transport=transport
        )

    def call(self, method, path, retries=3, **kwargs):
        for attempt in range(retries + 1):
            try:
                res = self.http.request(method, path, **kwargs)
            except httpx.TransportError as exc:
                if attempt == retries:
                    raise RunPodError("Could not reach RunPod. Check your connection.") from exc
                time.sleep(2**attempt)
                continue
            if (res.status_code == 429 or res.status_code >= 500) and attempt < retries:
                wait = res.headers.get("Retry-After", "")
                time.sleep(min(int(wait), 30) if wait.isdigit() else 2**attempt)
                continue
            break
        if res.status_code == 401:
            raise RunPodError("RunPod rejected the API key. Check it in Settings.", 401)
        if res.status_code >= 400:
            try:
                body = res.json()
                detail = body.get("detail") or body.get("title")
            except ValueError:
                detail = None
            raise RunPodError(f"RunPod: {detail or f'error {res.status_code}'}", res.status_code)
        return res.json() if res.content else None

    def gpus(self) -> list[dict]:
        found = self.call("GET", "/catalog/gpus", params={"include": "AVAILABILITY", "product": "POD"})["gpus"]
        result = []
        for g in found:
            price = g.get("price") or {}
            offers = {cloud: price.get(cloud.lower()) for cloud in ("SECURE", "COMMUNITY") if g.get(cloud.lower())}
            offers = {k: v for k, v in offers.items() if v}
            if g.get("manufacturer", "").upper() == "NVIDIA" and offers:
                result.append(
                    {
                        "id": g["id"],
                        "name": g["name"],
                        "memory_gb": g["memory"],
                        "prices": offers,
                        "availability": g.get("availability"),
                    }
                )
        return sorted(result, key=lambda g: min(g["prices"].values()))

    def create(self, body, key):
        # The idempotency key means a retried request can't rent a second GPU.
        return self.call("POST", "/pods", json=body, headers={"Idempotency-Key": key})

    def get(self, pod_id):
        try:
            return self.call("GET", f"/pods/{pod_id}")
        except RunPodError as exc:
            if exc.status == 404:
                return None
            raise

    def find(self, name):
        return [p for p in self.call("GET", "/pods")["pods"] if p["name"] == name]

    def delete(self, pod_id):
        try:
            self.call("DELETE", f"/pods/{pod_id}")
        except RunPodError as exc:
            if exc.status != 404:
                raise


class Agent:
    """Talks to agent.py on the pod."""

    def __init__(self, url, token, transport=None):
        headers = {"Authorization": f"Bearer {token}", "User-Agent": "distillation-studio"}
        self.http = httpx.Client(base_url=url, headers=headers, timeout=90, transport=transport)

    def _request(self, method, path, retries=4, **kwargs):
        for attempt in range(retries + 1):
            try:
                res = self.http.request(method, path, **kwargs)
                if res.status_code < 500:
                    res.raise_for_status()
                    return res
                error = httpx.HTTPStatusError(f"{res.status_code}", request=res.request, response=res)
            except httpx.TransportError as exc:
                error = exc
            if attempt < retries:
                time.sleep(2**attempt)
        raise error

    def status(self, retries=0):
        return self._request("GET", "/status", retries=retries).json()

    def upload(self, path: Path, remote: str, on_chunk=lambda n: None):
        with open(path, "rb") as f:
            offset = 0
            while True:
                data = f.read(CHUNK)
                if data or offset == 0:
                    self._request("PUT", f"/files/{quote(remote)}", params={"offset": offset}, content=data)
                    offset += len(data)
                    on_chunk(len(data))
                if len(data) < CHUNK:
                    return

    def download(self, remote: str, path: Path, size: int, offset: int = 0):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "r+b" if offset else "wb") as f:
            f.seek(offset)
            while offset < size:
                want = min(CHUNK, size - offset)
                params = {"offset": offset, "length": want}
                data = self._request("GET", f"/files/{quote(remote)}", params=params).content
                if not data:
                    raise RunPodError(f"The pod sent an incomplete copy of {remote}.")
                f.write(data)
                offset += len(data)

    def start(self, env):
        self._request("POST", "/start", json={"env": env})


def pod_body(name, compute, token, now=None) -> dict:
    agent = (resources.files("studio.worker") / "agent.py").read_bytes()
    stop_at = (now or datetime.now(UTC)) + timedelta(hours=compute["max_hours"])
    start = 'echo "$AGENT_CODE" | base64 -d > /agent.py && exec python3 /agent.py'
    return {
        "name": name,
        "image": IMAGE,
        "gpu": {"id": compute["gpu_id"], "count": 1, "minCudaVersion": CUDA},
        "cloud": compute["cloud"],
        "disk": compute["disk_gb"],
        "ports": [f"{AGENT_PORT}/http"],
        "entrypoint": ["/bin/bash", "-c"],
        "cmd": [start],
        "env": {
            "AGENT_CODE": base64.b64encode(agent).decode(),
            "AGENT_TOKEN": token,
            "AGENT_PORT": str(AGENT_PORT),
            "AGENT_ROOT": "/workspace/job",
        },
        "restarts": {"policy": "NEVER", "terminateOnExit": True},
        "stopAt": stop_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def proxy_url(pod_id):
    return f"https://{pod_id}-{AGENT_PORT}.proxy.runpod.net"


class RunPodBackend:
    def __init__(self, client=None, agent=Agent, url=proxy_url, wait=5):
        self._client, self._agent, self._url, self._wait = client, agent, url, wait

    @property
    def client(self):
        self._client = self._client or Client()
        return self._client

    def _connect(self, handle):
        return self._agent(self._url(handle["pod_id"]), handle["token"])

    def launch(self, ctx, folder, compute, handle):
        name = f"distillation-studio-{folder.name}"
        # The name is saved before asking for a pod, so even a crash mid-request can be cleaned up.
        handle.update(name=name, token=secrets.token_urlsafe(32), open=True)
        ctx.save_handle(handle)
        ctx.stage("Renting a GPU")
        pod = self.client.create(pod_body(name, compute, handle["token"]), key=f"{ctx.job_id}")
        handle.update(pod_id=pod["id"], cost_per_hour=pod.get("cost"), rented_at=time.time())
        ctx.save_handle(handle)
        ctx.event("log", message=f"Rented pod {pod['id']} at ${pod.get('cost') or 0:.2f} per hour.")

        agent = self._wait_until_ready(ctx, handle)
        files = [p for p in sorted(folder.rglob("*")) if p.is_file()]
        total = sum(p.stat().st_size for p in files)
        sent = 0

        def on_chunk(n):
            nonlocal sent
            sent += n
            ctx.check()
            ctx.progress(sent // 1024, max(1, total // 1024), "Uploading")

        for path in files:
            agent.upload(path, str(path.relative_to(folder)), on_chunk)
        token = config.get_secret("huggingface")
        agent.start({"HF_TOKEN": token} if token else {})
        handle["job_started"] = True
        ctx.save_handle(handle)
        ctx.stage("Installing training libraries")

    def _wait_until_ready(self, ctx, handle):
        ctx.stage("Waiting for the GPU to start")
        agent = self._connect(handle)
        deadline = time.time() + START_TIMEOUT
        while time.time() < deadline:
            ctx.check()
            pod = self.client.get(handle["pod_id"])
            if pod is None or pod["status"] in ("EXITED", "ERROR", "TERMINATED"):
                raise RunPodError("The pod stopped before it was ready. Try another GPU type.")
            if pod["status"] == "RUNNING":
                try:
                    agent.status()
                    return agent
                except httpx.HTTPError:
                    pass  # container is up, agent not listening yet
            ctx.sleep(self._wait)
        raise RunPodError("The pod did not start within 20 minutes. Try another GPU type.")

    def poll(self, folder, handle):
        try:
            status = self._connect(handle).status(retries=1)
            self._sync_events(folder, handle, status["files"])
        except httpx.HTTPError:
            return self._when_unreachable(handle)
        handle.pop("lost_since", None)
        if status["phase"] != "exited":
            phase = {"installing": "Installing training libraries", "starting": "Starting"}.get(status["phase"])
            return Poll("running", phase=phase)
        agent = self._connect(handle)
        try:
            if "status.json" in status["files"]:
                agent.download("status.json", folder / "status.json", status["files"]["status.json"])
                result = json.loads((folder / "status.json").read_text())
                return Poll(result["state"], result["error"])
            size = status["files"].get("worker.log", 0)
            agent.download("worker.log", folder / "worker.log", size)
        except httpx.HTTPError:
            return Poll("running")  # try again on the next poll
        from .local import _tail

        return Poll("failed", f"The training process stopped unexpectedly.\n{_tail(folder / 'worker.log')}")

    def _sync_events(self, folder, handle, files):
        local = folder / "events.jsonl"
        have = local.stat().st_size if local.exists() else 0
        size = files.get("events.jsonl", 0)
        if size > have:
            self._connect(handle).download("events.jsonl", local, size, offset=have)

    def _when_unreachable(self, handle):
        """A dropped connection is normal; a stopped pod is not."""
        since = handle.setdefault("lost_since", time.time())
        try:
            pod = self.client.get(handle["pod_id"])
        except RunPodError:
            return Poll("running", phase="Reconnecting")
        if pod is None or pod["status"] in ("EXITED", "ERROR", "TERMINATED"):
            return Poll("failed", "The pod stopped before the job finished. It may have reached its time limit.")
        if time.time() - since > LOST_AFTER:
            return Poll("failed", "The pod is running but has not answered for 10 minutes.")
        return Poll("running", phase="Reconnecting")

    def collect(self, ctx, folder, handle):
        ctx.stage("Downloading results")
        agent = self._connect(handle)
        files = agent.status(retries=4)["files"]
        for remote, size in files.items():
            if remote.startswith("adapter/") or remote in ("outputs.jsonl", "events.jsonl", "worker.log"):
                target = (folder / remote).resolve()
                if folder.resolve() not in target.parents:
                    raise RunPodError("The pod returned an unexpected file path.")
                agent.download(remote, target, size)

    def release(self, handle):
        if not handle.get("open"):
            return
        ids = [handle["pod_id"]] if "pod_id" in handle else [p["id"] for p in self.client.find(handle["name"])]
        for pod_id in ids:
            self.client.delete(pod_id)
        handle["open"] = False
        if "rented_at" in handle:
            handle["released_at"] = time.time()

    def can_resume(self, handle):
        return bool(handle.get("job_started") and handle.get("open"))
