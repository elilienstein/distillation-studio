from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass
class Poll:
    state: str  # "running", "finished" or "failed"
    error: str | None = None
    phase: str | None = None


class Backend(Protocol):
    """`handle` is a plain dict saved with the job, so a run survives closing and reopening the studio.

    `folder` is the job folder on this computer. Whatever happens elsewhere, a backend's work is done
    when this folder holds events.jsonl, outputs.jsonl and adapter/.
    """

    def launch(self, ctx, folder: Path, compute: dict, handle: dict) -> None:
        """Start the worker. Record anything that costs money in `handle` (and ctx.save_handle) at once."""

    def poll(self, folder: Path, handle: dict) -> Poll:
        """Report state and bring events.jsonl up to date."""

    def collect(self, ctx, folder: Path, handle: dict) -> None:
        """Bring the results into `folder`."""

    def release(self, handle: dict) -> None:
        """Stop the worker and free what it used. Safe to call more than once."""

    def can_resume(self, handle: dict) -> bool:
        """Whether a job with this handle got far enough to be picked up again."""
