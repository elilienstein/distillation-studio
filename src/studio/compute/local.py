"""Training on this computer: NVIDIA GPU, Apple GPU, or CPU for very small models."""

import json
import os
import platform
import shutil
import signal
import subprocess
import sys
from importlib import resources
from pathlib import Path

import psutil

from .. import config, paths
from ..errors import StudioError
from .base import Poll

PACKAGES = ("torch", "trl", "transformers", "peft", "accelerate", "datasets")


def detect() -> dict:
    """What this computer can train on."""
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run(
                [smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            ).stdout.strip()
            name, memory = out.splitlines()[0].rsplit(",", 1)
            return {"device": "cuda", "name": name.strip(), "memory_gb": round(float(memory) / 1024, 1)}
        except (subprocess.SubprocessError, OSError, ValueError, IndexError):
            pass
    ram = round(psutil.virtual_memory().total / 1024**3, 1)
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return {"device": "mps", "name": "Apple GPU", "memory_gb": ram}
    return {"device": "cpu", "name": "CPU only", "memory_gb": ram}


def env_ready() -> bool:
    python = paths.train_python()
    if not python.exists():
        return False
    code = f"from importlib.metadata import version; [version(p) for p in {PACKAGES!r}]"
    return subprocess.run([python, "-c", code], capture_output=True).returncode == 0


def setup_env(ctx):
    """Create the training environment. Big download, so it only happens when asked for."""
    env = paths.train_env()
    log_path = paths.home() / "setup.log"
    ctx.progress(0, 3, "Creating the environment")
    uv = shutil.which("uv")
    with open(log_path, "w") as log:

        def run(*cmd):
            proc = subprocess.Popen(cmd, stdout=log, stderr=log, start_new_session=True)
            while True:
                try:
                    code = proc.wait(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    if ctx.cancelled:
                        os.killpg(proc.pid, signal.SIGTERM)
                        ctx.check()
            if code:
                log.flush()
                raise StudioError(f"Setup failed. {_tail(log_path)}")

        if uv:
            run(uv, "venv", "--clear", "--python", "3.12", str(env))
            install = [uv, "pip", "install", "--python", str(paths.train_python())]
        else:
            run(sys.executable, "-m", "venv", "--clear", str(env))
            install = [str(paths.train_python()), "-m", "pip", "install"]
        ctx.progress(1, 3, "Installing PyTorch")
        torch = ["torch"]
        if sys.platform == "linux" and detect()["device"] == "cpu":
            torch += ["--index-url", "https://download.pytorch.org/whl/cpu"]
        run(*install, *torch)
        ctx.progress(2, 3, "Installing training libraries")
        with resources.as_file(resources.files("studio.worker") / "requirements.txt") as req:
            run(*install, "-r", str(req))
    ctx.progress(3, 3, "Ready")


def _tail(path: Path, lines: int = 6) -> str:
    try:
        text = path.read_text(errors="replace").strip()
    except OSError:
        return "No log was written."
    return "\n".join(text.splitlines()[-lines:])[-1200:]


class LocalBackend:
    def launch(self, ctx, folder, compute, handle):
        if not env_ready():
            raise StudioError("The training environment isn't installed yet. Set it up in Settings.")
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
        for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "RUNPOD_API_KEY"):  # not needed by training code
            env.pop(name, None)
        if token := config.get_secret("huggingface"):
            env["HF_TOKEN"] = token
        with open(folder / "worker.log", "ab") as log:
            proc = subprocess.Popen(
                [str(paths.train_python()), str(folder / "train.py"), str(folder)],
                cwd=folder,
                stdout=log,
                stderr=log,
                env=env,
                start_new_session=True,
            )
        handle.update(pid=proc.pid, started_at=psutil.Process(proc.pid).create_time())
        ctx.save_handle(handle)

    def _process(self, handle):
        """The worker, or None. The start time guards against a reused process id."""
        try:
            proc = psutil.Process(handle["pid"])
            same = abs(proc.create_time() - handle["started_at"]) < 1
            return proc if same and proc.status() != psutil.STATUS_ZOMBIE else None
        except (psutil.NoSuchProcess, KeyError):
            return None

    def poll(self, folder, handle):
        alive = self._process(handle) is not None  # before reading status, so a clean exit isn't misread
        try:
            status = json.loads((folder / "status.json").read_text())
            return Poll(status["state"], status["error"])
        except FileNotFoundError:
            pass
        if alive:
            return Poll("running")
        return Poll("failed", f"The training process stopped unexpectedly.\n{_tail(folder / 'worker.log')}")

    def collect(self, ctx, folder, handle):
        pass  # the worker already wrote into this folder

    def release(self, handle):
        proc = self._process(handle)
        if not proc:
            return
        family = [proc, *proc.children(recursive=True)]
        for p in family:
            try:
                p.terminate()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(family, timeout=10)
        for p in alive:
            p.kill()

    def can_resume(self, handle):
        return "pid" in handle
