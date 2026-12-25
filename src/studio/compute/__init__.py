"""Places a training job can run. Each backend offers the same five calls (see base.Backend)."""

from ..errors import StudioError
from .base import Backend, Poll
from .local import LocalBackend
from .runpod import RunPodBackend

BACKENDS = {"local": LocalBackend, "runpod": RunPodBackend}


def get(kind: str) -> Backend:
    if kind not in BACKENDS:
        raise StudioError(f"Unknown compute option: {kind}")
    return BACKENDS[kind]()


__all__ = ["Backend", "Poll", "get"]
