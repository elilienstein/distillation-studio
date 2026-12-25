"""Turning a run into a job folder, following it to the end, and storing what comes back."""

import json
import logging
import shutil
import time
from importlib import resources
from pathlib import Path

from . import compute, datasets, db, hub, jobs, judge, paths
from .errors import Cancelled, StudioError

log = logging.getLogger("studio")
POLL_SECONDS = 2
MIN_PAIRS = 8
STAGES = {
    "loading": "Loading the model",
    "training": "Training",
    "saving": "Saving",
    "answering": "Answering held-out prompts",
    "finished": "Finishing",
}
DEFAULTS = {
    "sft": {"epochs": 3, "learning_rate": 2e-4},
    "dpo": {"epochs": 1, "learning_rate": 2e-5},
}


def create_run(project_id, dataset_id, method, name, base_model, parent_id, params, where) -> dict:
    dataset = db.one("SELECT * FROM datasets WHERE id = ? AND project_id = ?", dataset_id, project_id)
    if not dataset:
        raise StudioError("Choose a dataset.")
    counts = datasets.counts(dataset_id)
    if not counts["test"] or not counts["train"]:
        raise StudioError("Split the dataset into training and test sets first.")
    parent = None
    if parent_id:
        parent = db.one("SELECT * FROM runs WHERE id = ? AND project_id = ?", parent_id, project_id)
        if not parent or not adapter_dir(parent_id).is_dir():
            raise StudioError("The version to continue from has no saved model.")
        base_model = parent["base_model"]
        if leaked := datasets.leaked_prompts(dataset_id, parent_id):
            raise StudioError(
                f"{leaked} test prompts in this dataset were used to train the version you're continuing from, "
                "so the score would be inflated. Use the same dataset as before, or start from the original model."
            )
    if method == "dpo":
        if not parent:
            raise StudioError("Preference tuning continues from a finished version. Choose one.")
        if parent["dataset_id"] != dataset_id:
            raise StudioError("Preference tuning uses the comparisons from the version it continues.")
        pairs = len(judge.preference_pairs(parent_id))
        if pairs < MIN_PAIRS:
            raise StudioError(
                f"Only {pairs} usable preference pairs came out of that version's comparisons; at least {MIN_PAIRS} "
                "are needed. Use a larger preference set, or judge the version first."
            )
    if not base_model:
        raise StudioError("Choose a model.")
    if where["kind"] == "local" and db.scalar(
        "SELECT COUNT(*) FROM jobs j JOIN runs r ON r.id = j.ref_id WHERE j.kind = 'train' "
        "AND j.status = 'running' AND json_extract(r.compute, '$.kind') = 'local'"
    ):
        raise StudioError("Another run is already training on this computer. Wait for it or use RunPod.")
    return db.insert(
        "runs",
        id=db.new_id(),
        project_id=project_id,
        dataset_id=dataset_id,
        parent_id=parent_id,
        name=name,
        method=method,
        base_model=base_model,
        params=params,
        compute=where,
        created=time.time(),
    )


def adapter_dir(run_id) -> Path:
    return paths.run_dir(run_id) / "adapter"


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare(run) -> Path:
    """Everything the worker needs, in one folder."""
    folder = paths.run_dir(run["id"])
    folder.mkdir(parents=True, exist_ok=True)
    rows = db.all(
        "SELECT * FROM examples WHERE dataset_id = ? AND split IS NOT NULL AND response IS NOT NULL ORDER BY id",
        run["dataset_id"],
    )
    by_split = {s: [r for r in rows if r["split"] == s] for s in datasets.SPLITS}

    def shape(r):
        return {"id": r["id"], "prompt": r["prompt"], "response": r["response"]}

    if run["method"] == "sft":
        _write_jsonl(folder / "train.jsonl", map(shape, by_split["train"]))
        _write_jsonl(folder / "validation.jsonl", map(shape, by_split["preference"]))
    else:
        _write_jsonl(folder / "pairs.jsonl", judge.preference_pairs(run["parent_id"]))
    # The preference prompts are answered too: those comparisons feed a later DPO stage.
    asked = by_split["test"] + by_split["preference"]
    _write_jsonl(folder / "prompts.jsonl", [{"id": r["id"], "prompt": r["prompt"]} for r in asked])

    job = {**run["params"], "method": run["method"], "base_model": run["base_model"]}
    job["base_ids"] = [r["id"] for r in by_split["test"]]
    if run["parent_id"]:
        shutil.copytree(adapter_dir(run["parent_id"]), folder / "init_adapter", dirs_exist_ok=True)
        job["init_adapter"] = "init_adapter"
    if Path(run["base_model"]).is_absolute():
        source = Path(hub.check_folder(run["base_model"])["id"])
        if run["compute"]["kind"] != "local":
            shutil.copytree(source, folder / "base_model", dirs_exist_ok=True, ignore=shutil.ignore_patterns(".*"))
            job["base_model"] = "./base_model"
    (folder / "job.json").write_text(json.dumps(job, indent=2))
    for name in ("train.py",) + (("requirements.txt",) if run["compute"]["kind"] != "local" else ()):
        (folder / name).write_bytes((resources.files("studio.worker") / name).read_bytes())
    return folder


def run_job(run_id, resume_handle=None, backend=None):
    """The function a training job executes."""

    def work(ctx):
        run = db.one("SELECT * FROM runs WHERE id = ?", run_id)
        where = backend or compute.get(run["compute"]["kind"])
        handle = resume_handle or {}
        try:
            if not resume_handle:
                ctx.stage("Preparing files")
                folder = prepare(run)
                where.launch(ctx, folder, run["compute"], handle)
            folder = paths.run_dir(run_id)
            follow(ctx, where, folder, handle)
            where.collect(ctx, folder, handle)
            _ingest_events(ctx, folder, handle)
            _store_outputs(run_id, folder)
        finally:
            _release(ctx, where, handle)
            shutil.rmtree(paths.run_dir(run_id) / "base_model", ignore_errors=True)
        if run["params"].get("auto_judge", True):
            return lambda: start_judging(run_id)
        return None

    return work


def follow(ctx, where, folder, handle):
    failures = 0
    while True:
        ctx.check()
        try:
            state = where.poll(folder, handle)
            failures = 0
        except (OSError, StudioError):
            failures += 1
            if failures > 30:
                raise
            ctx.sleep(POLL_SECONDS)
            continue
        _ingest_events(ctx, folder, handle)
        if state.phase:
            ctx.stage(state.phase)
        ctx.save_handle(handle)
        if state.state == "failed":
            raise StudioError(state.error or "Training failed.")
        if state.state == "finished":
            return
        ctx.sleep(POLL_SECONDS)


def _ingest_events(ctx, folder, handle):
    """Copy new complete lines from the worker's event file into the database."""
    path = folder / "events.jsonl"
    if not path.exists():
        return
    with open(path, "rb") as f:
        f.seek(handle.get("events_read", 0))
        chunk = f.read()
    end = chunk.rfind(b"\n") + 1
    for line in chunk[:end].splitlines():
        event = json.loads(line)
        type_, ts = event.pop("type"), event.pop("ts")
        if type_ == "error":
            continue  # reported once, as the job's own error
        if type_ == "stage":
            ctx.progress(0, event.get("total_steps") or 0, STAGES.get(event["stage"], event["stage"]))
        elif type_ == "metric":
            ctx.progress(event["step"], event["total_steps"])
        elif type_ == "generated":
            ctx.progress(event["done"], event["total"])
        ctx.event(type_, ts, **event)
    handle["events_read"] = handle.get("events_read", 0) + end
    ctx.save_handle(handle)


def _store_outputs(run_id, folder):
    with open(folder / "outputs.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    db.insert_many(
        "outputs",
        [
            {"run_id": run_id, "example_id": r["id"], "which": r["which"], "text": r["text"], "cut_off": r["cut_off"]}
            for r in rows
        ],
        replace=True,
    )


def _release(ctx, where, handle):
    try:
        where.release(handle)
    except Exception as exc:  # must not hide the job's own result, and must never be silent
        log.exception("could not release compute")
        ctx.event(
            "warning",
            message=f"The rented GPU could not be shut down ({exc}). It may still be charging you: check "
            "https://console.runpod.io/pods. The studio tries again when it next starts.",
        )
    ctx.save_handle(handle)


def start_training(run_id):
    run = db.one("SELECT * FROM runs WHERE id = ?", run_id)
    return jobs.start("train", run["project_id"], run_id, run_job(run_id))


def start_judging(run_id):
    run = db.one("SELECT * FROM runs WHERE id = ?", run_id)
    if not db.scalar("SELECT COUNT(*) FROM outputs WHERE run_id = ?", run_id):
        raise StudioError("This version has no answers to judge yet.")
    project = db.one("SELECT * FROM projects WHERE id = ?", run["project_id"])
    return jobs.start("judge", run["project_id"], run_id, lambda ctx: judge.judge_run(ctx, project, run))


def recover():
    """After a restart: pick training back up where possible, and shut down any pod left behind."""
    for job in db.all("SELECT * FROM jobs WHERE status IN ('queued', 'running')"):
        run = db.one("SELECT * FROM runs WHERE id = ?", job["ref_id"]) if job["kind"] == "train" else None
        if run and compute.get(run["compute"]["kind"]).can_resume(job["handle"]):
            jobs.launch(job["id"], run_job(run["id"], resume_handle=job["handle"]))
        else:
            db.update(
                "jobs",
                job["id"],
                status="interrupted",
                finished=time.time(),
                error="The studio closed while this was running.",
            )
    for job in db.all("SELECT * FROM jobs WHERE kind = 'train' AND status != 'running'"):
        if job["handle"].get("open"):
            _release(jobs.Context(job["id"]), compute.get("runpod"), job["handle"])


__all__ = ["Cancelled", "create_run", "recover", "start_judging", "start_training"]
