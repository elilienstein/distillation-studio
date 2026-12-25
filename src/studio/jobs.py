"""Background jobs: one thread each, with progress and events in the database for the UI to read."""

import logging
import threading
import time
import traceback

from . import db
from .errors import Cancelled, StudioError

log = logging.getLogger("studio")
_active: dict[str, "Context"] = {}
_lock = threading.Lock()
ACTIVE = ("queued", "running")


class Context:
    def __init__(self, job_id):
        self.job_id = job_id
        self._stop = threading.Event()
        self._lock = threading.Lock()

    @property
    def cancelled(self):
        return self._stop.is_set()

    def cancel(self):
        self._stop.set()

    def check(self):
        if self.cancelled:
            raise Cancelled

    def sleep(self, seconds):
        self._stop.wait(seconds)
        self.check()

    def stage(self, name):
        db.update("jobs", self.job_id, stage=name)

    def progress(self, done, total, stage=None):
        values = {"done": done, "total": total}
        if stage:
            values["stage"] = stage
        db.update("jobs", self.job_id, **values)

    def advance(self, n):
        db.execute("UPDATE jobs SET done = done + ? WHERE id = ?", n, self.job_id)

    def event(self, type_, ts=None, **data):
        db.add_event(self.job_id, type_, ts, **data)

    def save_handle(self, handle):
        db.update("jobs", self.job_id, handle=handle)


def start(kind, project_id, ref_id, fn) -> dict:
    """Run fn(ctx) in the background. Refuses a second job of the same kind for the same thing."""
    with _lock:
        if db.one(
            "SELECT id FROM jobs WHERE kind = ? AND ref_id IS ? AND status IN ('queued','running')", kind, ref_id
        ):
            raise StudioError("This is already running.")
        job = db.insert(
            "jobs",
            id=db.new_id(),
            project_id=project_id,
            kind=kind,
            ref_id=ref_id,
            status="running",
            created=time.time(),
            started=time.time(),
        )
        launch(job["id"], fn)
    return job


def launch(job_id, fn):
    ctx = Context(job_id)
    _active[job_id] = ctx
    threading.Thread(target=_run, args=(ctx, fn), name=f"job-{job_id}", daemon=True).start()


def _run(ctx, fn):
    status, error, after = "finished", None, None
    try:
        after = fn(ctx)
    except Cancelled:
        status = "cancelled"
    except StudioError as exc:
        status, error = "failed", str(exc)
    except Exception as exc:  # the job's thread is the last place this can be reported
        log.exception("job %s failed", ctx.job_id)
        status, error = "failed", f"Unexpected problem: {type(exc).__name__}: {exc}"
        ctx.event("log", message=traceback.format_exc()[-3000:])
    if error:
        ctx.event("error", message=error)
    db.update("jobs", ctx.job_id, status=status, error=error, finished=time.time())
    _active.pop(ctx.job_id, None)
    if status == "finished" and callable(after):
        try:
            after()
        except StudioError as exc:
            ctx.event("warning", message=str(exc))


def cancel(job_id):
    if ctx := _active.get(job_id):
        ctx.cancel()


def latest(kind, ref_id):
    return db.one("SELECT * FROM jobs WHERE kind = ? AND ref_id IS ? ORDER BY created DESC LIMIT 1", kind, ref_id)


def public(job):
    """Job as sent to the browser: the handle holds a pod token, so only chosen fields leave."""
    if not job:
        return None
    handle = job.pop("handle", {})
    keep = ("pod_id", "cost_per_hour", "rented_at", "released_at", "open")
    return {**job, "cloud": {k: handle.get(k) for k in keep} if "name" in handle else None}
