"""App settings (in the database) and secrets (environment, or a private file next to it)."""

import json
import os

from . import db, paths

SECRETS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai_compatible": "OPENAI_API_KEY",
    "runpod": "RUNPOD_API_KEY",
    "huggingface": "HF_TOKEN",
}

DEFAULT_LLM = {
    "writer": {"provider": "anthropic", "model": "claude-opus-5-6", "base_url": ""},
    "judge": {"provider": "anthropic", "model": "claude-opus-5-6", "base_url": ""},
}


def _file():
    return paths.home() / "secrets.json"


def _stored() -> dict:
    try:
        return json.loads(_file().read_text())
    except FileNotFoundError:
        return {}


def get_secret(name: str) -> str | None:
    return os.environ.get(SECRETS[name]) or _stored().get(name)


def set_secret(name: str, value: str):
    stored = _stored()
    if value:
        stored[name] = value
    else:
        stored.pop(name, None)
    tmp = _file().with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(stored, f)
    os.replace(tmp, _file())


def secret_status() -> dict:
    """Where each key comes from. Never the key itself."""
    stored = _stored()
    return {
        name: "environment" if os.environ.get(env) else "saved" if name in stored else None
        for name, env in SECRETS.items()
    }


def llm(role: str) -> dict:
    return db.get_setting(f"llm.{role}") or DEFAULT_LLM[role]


def set_llm(role: str, value: dict):
    db.set_setting(f"llm.{role}", value)
