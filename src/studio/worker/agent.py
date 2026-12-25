"""Tiny HTTP server that runs on a rented GPU pod. Standard library only.

RunPod's proxy URL is public, so every request needs the bearer token created for this one job.
Files move in chunks because the proxy limits request size and closes requests after 100 seconds.
"""

import hmac
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(os.environ.get("AGENT_ROOT", "/workspace/job")).resolve()
TOKEN = os.environ["AGENT_TOKEN"]
PORT = int(os.environ.get("AGENT_PORT", "8000"))
MAX_CHUNK = 32 * 1024 * 1024
IDLE_LIMIT = 30 * 60
state = {"phase": "idle", "exit_code": None}
lock = threading.Lock()
last_contact = [time.time()]


def run_job(env):
    log = open(ROOT / "worker.log", "ab")
    merged = {**os.environ, **env, "PYTHONUNBUFFERED": "1"}
    merged.pop("AGENT_TOKEN", None)
    try:
        if (ROOT / "requirements.txt").exists():
            state["phase"] = "installing"
            code = subprocess.call(
                [sys.executable, "-m", "pip", "install", "--break-system-packages", "-r", "requirements.txt"],
                cwd=ROOT,
                stdout=log,
                stderr=log,
                env=merged,
            )
            if code:
                state.update(phase="exited", exit_code=code)
                return
        state["phase"] = "running"
        code = subprocess.call([sys.executable, "train.py", "."], cwd=ROOT, stdout=log, stderr=log, env=merged)
        state.update(phase="exited", exit_code=code)
    except Exception as exc:
        log.write(f"agent error: {exc}\n".encode())
        state.update(phase="exited", exit_code=-1)
    finally:
        log.close()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, code, body=b"", kind="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def allowed(self):
        given = self.headers.get("Authorization", "")
        if hmac.compare_digest(given.encode(), f"Bearer {TOKEN}".encode()):
            last_contact[0] = time.time()
            return True
        self.close_connection = True  # the request body was not read
        self.reply(401, {"error": "unauthorized"})
        return False

    def target(self, path):
        full = (ROOT / unquote(path)).resolve()
        if full != ROOT and ROOT not in full.parents:
            raise ValueError("path outside the job folder")
        return full

    def read_body(self):
        size = int(self.headers.get("Content-Length", 0))
        if size > MAX_CHUNK:
            raise ValueError("chunk too large")
        return self.rfile.read(size)

    def handle_safely(self, action):
        if not self.allowed():
            return
        try:
            action()
        except (ValueError, OSError) as exc:
            self.close_connection = True
            self.reply(400, {"error": str(exc)})

    def do_GET(self):
        self.handle_safely(self.get)

    def do_PUT(self):
        self.handle_safely(self.put)

    def do_POST(self):
        self.handle_safely(self.post)

    def get(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        if url.path == "/status":
            files = {
                str(p.relative_to(ROOT)): p.stat().st_size
                for p in ROOT.rglob("*")
                if p.is_file() and "checkpoints" not in p.parts
            }
            return self.reply(200, {**state, "files": files})
        if url.path.startswith("/files/"):
            path = self.target(url.path[len("/files/") :])
            if not path.is_file():
                return self.reply(404, {"error": "not found"})
            offset = int(query.get("offset", ["0"])[0])
            length = min(int(query.get("length", [str(MAX_CHUNK)])[0]), MAX_CHUNK)
            with open(path, "rb") as f:
                f.seek(offset)
                return self.reply(200, f.read(length), "application/octet-stream")
        self.reply(404, {"error": "not found"})

    def put(self):
        url = urlparse(self.path)
        path = self.target(url.path[len("/files/") :])
        offset = int(parse_qs(url.query).get("offset", ["0"])[0])
        body = self.read_body()
        path.parent.mkdir(parents=True, exist_ok=True)
        # Writing at an explicit offset makes a retried chunk harmless.
        with open(path, "r+b" if offset and path.exists() else "wb") as f:
            f.seek(offset)
            f.write(body)
        self.reply(200, {"size": path.stat().st_size})

    def post(self):
        body = json.loads(self.read_body() or b"{}")
        if self.path != "/start":
            return self.reply(404, {"error": "not found"})
        with lock:
            if state["phase"] != "idle":
                return self.reply(200, {"already": True, **state})
            state["phase"] = "starting"
        threading.Thread(target=run_job, args=(body.get("env", {}),), daemon=True).start()
        self.reply(200, state)


def quit_if_abandoned():
    """If the studio goes away before handing over a job, exit so the pod ends instead of billing."""
    while state["phase"] == "idle":
        if time.time() - last_contact[0] > IDLE_LIMIT:
            os._exit(0)
        time.sleep(30)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=quit_if_abandoned, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
