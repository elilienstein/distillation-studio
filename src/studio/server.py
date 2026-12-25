"""HTTP API for the browser UI. Local only: see `guard` for how other sites and users are kept out."""

import hmac
import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from importlib import resources
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field, StringConstraints

from . import __version__, config, datasets, db, generate, hub, jobs, judge, training
from .compute import local
from .compute.runpod import Client as RunPodClient
from .errors import StudioError

log = logging.getLogger("studio")
COOKIE = "studio_session"
LOCAL_HOSTS = {"127.0.0.1", "localhost"}

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, max_length=20000)]


class Criterion(BaseModel):
    name: Name
    description: Text = ""


class ProjectIn(BaseModel):
    name: Name
    task: Text = ""
    system_prompt: Text = ""
    rubric: list[Criterion] = Field(min_length=1, max_length=8)


class ImportIn(BaseModel):
    name: Name
    upload_id: str
    chat: str | None = None
    prompt: str | None = None
    response: str | None = None
    system: str | None = None
    group: str | None = None


class GenerateIn(BaseModel):
    name: Name
    scenarios: list[Text] = Field(default=[], max_length=50)
    styles: list[Text] = Field(default=[], max_length=20)
    per_combo: int = Field(ge=1, le=100)


class SplitIn(BaseModel):
    preference: float = Field(ge=0, le=0.6)
    test: float = Field(gt=0, le=0.6)


class Params(BaseModel):
    epochs: float = Field(gt=0, le=50)
    learning_rate: float = Field(gt=0, le=0.01)
    batch_size: int = Field(2, ge=1, le=64)
    grad_accum: int = Field(4, ge=1, le=64)
    max_length: int = Field(1024, ge=64, le=32768)
    max_new_tokens: int = Field(512, ge=8, le=4096)
    lora_r: int = Field(16, ge=1, le=256)
    lora_alpha: int = Field(32, ge=1, le=512)
    dpo_beta: float = Field(0.1, gt=0, le=1)
    load_in_4bit: bool = True
    include_base: bool = True
    auto_judge: bool = True


class LocalCompute(BaseModel):
    kind: Literal["local"]


class RunPodCompute(BaseModel):
    kind: Literal["runpod"]
    gpu_id: str
    gpu_name: str = ""
    cloud: Literal["SECURE", "COMMUNITY"] = "SECURE"
    max_hours: float = Field(3, ge=0.25, le=48)
    disk_gb: int = Field(60, ge=30, le=1000)


class RunIn(BaseModel):
    name: Name
    dataset_id: str
    method: Literal["sft", "dpo"]
    base_model: str = ""
    parent_id: str | None = None
    params: Params
    max_cost: float | None = None  # what the user was shown and agreed to, in US dollars
    compute: LocalCompute | RunPodCompute = Field(discriminator="kind")


class SecretIn(BaseModel):
    value: Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)]


class LlmIn(BaseModel):
    provider: Literal["anthropic", "openai_compatible"]
    model: Name
    base_url: str = ""


class FolderIn(BaseModel):
    path: Name


def need(table, id_):
    row = db.one(f"SELECT * FROM {table} WHERE id = ?", id_)
    if not row:
        raise StudioError("That item no longer exists.")
    return row


def dataset_view(d):
    job = jobs.latest("generate", d["id"])
    runs = db.scalar("SELECT COUNT(*) FROM runs WHERE dataset_id = ?", d["id"])
    return {**d, "counts": datasets.counts(d["id"]), "job": jobs.public(job), "runs": runs}


def run_view(r):
    summary = judge.summarize(r["id"])
    return {
        **r,
        "has_model": training.adapter_dir(r["id"]).is_dir(),
        "folder": str(training.adapter_dir(r["id"])),
        "train_job": jobs.public(jobs.latest("train", r["id"])),
        "judge_job": jobs.public(jobs.latest("judge", r["id"])),
        "results": summary,
        "pairs": len(judge.preference_pairs(r["id"])),
        "outputs": db.scalar("SELECT COUNT(*) FROM outputs WHERE run_id = ? AND which = 'tuned'", r["id"]),
    }


def check_price(body: RunIn):
    """Refuse to rent when the live price is above the maximum the user agreed to."""
    if body.max_cost is None:
        raise StudioError("Confirm the maximum cost before renting a GPU.")
    offer = next((g for g in RunPodClient().gpus() if g["id"] == body.compute.gpu_id), None)
    price = offer and offer["prices"].get(body.compute.cloud)
    if not price:
        raise StudioError("That GPU is no longer offered. Choose another.")
    if price * body.compute.max_hours > body.max_cost + 0.01:
        raise StudioError(
            f"The price is now ${price:.2f} per hour, more than you were shown. Reopen this form to see it."
        )


def create_app(token: str) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app):
        db.init()
        threading.Thread(target=training.recover, daemon=True).start()
        yield

    app = FastAPI(
        title="Distillation Studio",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @app.middleware("http")
    async def guard(request: Request, call_next):
        """This API can spend money and read files, so being on localhost isn't protection enough.

        The Host check stops DNS rebinding, the cookie stops other users of this computer, and the custom
        header stops other websites from sending requests with the cookie.
        """
        if urlsplit(f"//{request.headers.get('host', '')}").hostname not in LOCAL_HOSTS:
            return JSONResponse({"error": "Open the studio through localhost."}, 403)
        given = request.query_params.get("token")
        if request.url.path == "/" and given:
            if hmac.compare_digest(given.encode(), token.encode()):
                response = RedirectResponse("/", 303)
                response.set_cookie(COOKIE, token, httponly=True, samesite="strict", max_age=30 * 86400)
                return response
        if not hmac.compare_digest(request.cookies.get(COOKIE, "").encode(), token.encode()):
            if request.url.path.startswith("/api/"):
                return JSONResponse({"error": "Open the link printed in the terminal to sign in."}, 401)
            return HTMLResponse(
                "<p style='font:16px system-ui;margin:3rem'>Open the link printed in the terminal where you "
                "started Distillation Studio.</p>",
                401,
            )
        if request.method not in ("GET", "HEAD") and request.headers.get("x-studio") != "1":
            return JSONResponse({"error": "Request blocked."}, 403)
        return await call_next(request)

    @app.exception_handler(StudioError)
    async def studio_error(_request, exc):
        return JSONResponse({"error": str(exc)}, 400)

    @app.exception_handler(RequestValidationError)
    async def invalid(_request, exc):
        first = exc.errors()[0]
        field = str(first["loc"][-1]).replace("_", " ").capitalize()
        return JSONResponse({"error": f"{field}: {first['msg']}"}, 422)

    # ---- projects

    @app.get("/api/projects")
    def list_projects():
        return db.all(
            """SELECT p.*, (SELECT COUNT(*) FROM datasets d WHERE d.project_id = p.id) AS datasets,
                      (SELECT COUNT(*) FROM runs r WHERE r.project_id = p.id) AS runs
               FROM projects p ORDER BY created DESC"""
        )

    @app.post("/api/projects")
    def create_project(body: ProjectIn):
        return db.insert("projects", id=db.new_id(), created=time.time(), **body.model_dump())

    @app.put("/api/projects/{pid}")
    def edit_project(pid: str, body: ProjectIn):
        need("projects", pid)
        db.update("projects", pid, **body.model_dump())
        return need("projects", pid)

    @app.get("/api/projects/{pid}")
    def get_project(pid: str):
        project = need("projects", pid)
        return {
            **project,
            "datasets": [
                dataset_view(d)
                for d in db.all("SELECT * FROM datasets WHERE project_id = ? ORDER BY created DESC", pid)
            ],
            "runs": [run_view(r) for r in db.all("SELECT * FROM runs WHERE project_id = ? ORDER BY created", pid)],
        }

    # ---- data

    @app.post("/api/uploads")
    def upload(file: Annotated[UploadFile, File()]):
        raw = file.file.read(datasets.MAX_UPLOAD + 1)
        if len(raw) > datasets.MAX_UPLOAD:
            raise StudioError("This file is over 200 MB. The studio is meant for smaller datasets.")
        return datasets.preview(file.filename or "", raw)

    @app.post("/api/projects/{pid}/datasets/import")
    def import_dataset(pid: str, body: ImportIn):
        need("projects", pid)
        mapping = body.model_dump(exclude={"name", "upload_id"})
        return dataset_view(datasets.import_rows(pid, body.name, body.upload_id, mapping))

    @app.post("/api/projects/{pid}/datasets/generate")
    def generate_dataset(pid: str, body: GenerateIn):
        project = need("projects", pid)
        params = body.model_dump(exclude={"name"})
        params["scenarios"] = [s for s in params["scenarios"] if s]
        params["styles"] = [s for s in params["styles"] if s]
        if generate.plan(params["scenarios"], params["styles"], body.per_combo)["examples"] > 5000:
            raise StudioError("That is more than 5,000 examples. Use fewer situations, styles or examples each.")
        if not project["task"]:
            raise StudioError("Describe the task in the project settings first, so there is something to write about.")
        dataset = datasets.create(pid, body.name, "generated", {"params": params})
        jobs.start("generate", pid, dataset["id"], lambda ctx: generate.synthesize(ctx, project, dataset, params))
        return dataset_view(dataset)

    @app.post("/api/datasets/{did}/answer")
    def answer_dataset(did: str):
        dataset = need("datasets", did)
        project = need("projects", dataset["project_id"])
        if not datasets.counts(did)["missing"]:
            raise StudioError("Every example already has a response.")
        jobs.start("generate", project["id"], did, lambda ctx: generate.answer_missing(ctx, project, dataset))
        return dataset_view(dataset)

    @app.post("/api/datasets/{did}/split")
    def split_dataset(did: str, body: SplitIn):
        dataset = need("datasets", did)
        job = jobs.latest("generate", did)
        if job and job["status"] in jobs.ACTIVE:
            raise StudioError("Wait until writing has finished.")
        datasets.split(did, body.preference, body.test)
        return dataset_view(dataset)

    @app.get("/api/datasets/{did}/examples")
    def list_examples(did: str, split: str = "", q: str = "", offset: int = 0):
        where, args = "dataset_id = ?", [did]
        if split:
            where, args = where + " AND split = ?", [*args, split]
        if q:
            safe = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            where += " AND (prompt LIKE ? ESCAPE '\\' OR response LIKE ? ESCAPE '\\')"
            args += [f"%{safe}%"] * 2
        return {
            "total": db.scalar(f"SELECT COUNT(*) FROM examples WHERE {where}", *args),
            "rows": db.all(f"SELECT * FROM examples WHERE {where} ORDER BY id LIMIT 25 OFFSET ?", *args, offset),
        }

    @app.delete("/api/examples/{eid}")
    def delete_example(eid: int):
        example = need("examples", eid)
        if db.scalar("SELECT COUNT(*) FROM runs WHERE dataset_id = ?", example["dataset_id"]):
            raise StudioError("This dataset has training runs, so its examples are locked.")
        db.execute("DELETE FROM examples WHERE id = ?", eid)
        return {}

    @app.get("/api/datasets/{did}/download")
    def download_dataset(did: str):
        dataset = need("datasets", did)
        rows = db.all("SELECT * FROM examples WHERE dataset_id = ? ORDER BY id", did)

        def lines():
            for r in rows:
                messages = r["prompt"] + ([{"role": "assistant", "content": r["response"]}] if r["response"] else [])
                yield (
                    json.dumps({"messages": messages, "split": r["split"], "group": r["grp"]}, ensure_ascii=False)
                    + "\n"
                )

        headers = {"Content-Disposition": f'attachment; filename="dataset-{dataset["id"]}.jsonl"'}
        return StreamingResponse(lines(), media_type="application/x-ndjson", headers=headers)

    # ---- models

    @app.get("/api/models/search")
    def search_models(q: str = "", max_params_b: float | None = None):
        return hub.search(q, max_params_b)

    @app.get("/api/models/local")
    def local_models():
        return hub.local_models()

    @app.post("/api/models/folders")
    def add_folder(body: FolderIn):
        return hub.add_folder(body.path)

    # ---- runs

    @app.post("/api/projects/{pid}/runs")
    def create_run(pid: str, body: RunIn):
        need("projects", pid)
        if body.compute.kind == "local" and not local.env_ready():
            raise StudioError("Set up training on this computer in Settings first.")
        if body.compute.kind == "runpod" and not config.get_secret("runpod"):
            raise StudioError("Add a RunPod API key in Settings first.")
        if body.compute.kind == "runpod":
            check_price(body)
        run = training.create_run(
            pid,
            body.dataset_id,
            body.method,
            body.name,
            body.base_model.strip(),
            body.parent_id,
            body.params.model_dump(),
            body.compute.model_dump(),
        )
        training.start_training(run["id"])
        return run_view(run)

    @app.post("/api/runs/{rid}/judge")
    def judge_run(rid: str):
        need("runs", rid)
        training.start_judging(rid)
        return run_view(need("runs", rid))

    @app.get("/api/runs/{rid}/answers")
    def run_answers(rid: str, opponent: Literal["reference", "base"] = "reference", winner: str = "", offset: int = 0):
        run = need("runs", rid)
        sql = """FROM examples e
            JOIN outputs t ON t.example_id = e.id AND t.run_id = ? AND t.which = 'tuned'
            LEFT JOIN outputs b ON b.example_id = e.id AND b.run_id = t.run_id AND b.which = 'base'
            LEFT JOIN judgments j ON j.example_id = e.id AND j.run_id = t.run_id AND j.opponent = ?
            WHERE e.dataset_id = ? AND e.split = 'test'"""
        args = [rid, opponent, run["dataset_id"]]
        if winner:
            sql, args = sql + " AND j.winner = ?", [*args, winner]
        rows = db.all(
            f"""SELECT e.id, e.prompt, e.response, t.text AS tuned, t.cut_off, b.text AS base, j.winner, j.reason,
                COALESCE(j.scores, '{{}}') AS scores {sql} ORDER BY e.id LIMIT 10 OFFSET ?""",
            *args,
            offset,
        )
        return {"total": db.scalar(f"SELECT COUNT(*) {sql}", *args), "rows": rows}

    # ---- jobs

    @app.get("/api/jobs/{jid}")
    def get_job(jid: str, after: int = 0):
        job = jobs.public(need("jobs", jid))
        job["events"] = db.all(
            "SELECT id, ts, type, data FROM events WHERE job_id = ? AND id > ? ORDER BY id LIMIT 5000", jid, after
        )
        return job

    @app.post("/api/jobs/{jid}/cancel")
    def cancel_job(jid: str):
        jobs.cancel(jid)
        return {}

    # ---- settings

    @app.get("/api/settings")
    def get_settings():
        return {
            "secrets": config.secret_status(),
            "writer": config.llm("writer"),
            "judge": config.llm("judge"),
            "computer": {**local.detect(), "ready": local.env_ready()},
            "setup_job": jobs.public(jobs.latest("setup", None)),
            "version": __version__,
        }

    @app.put("/api/settings/secrets/{name}")
    def put_secret(name: Literal["anthropic", "openai_compatible", "runpod", "huggingface"], body: SecretIn):
        config.set_secret(name, body.value)
        return config.secret_status()

    @app.put("/api/settings/llm/{role}")
    def put_llm(role: Literal["writer", "judge"], body: LlmIn):
        if body.provider == "openai_compatible" and urlsplit(body.base_url).scheme not in ("http", "https"):
            raise StudioError("Enter the server address, for example http://localhost:11434/v1.")
        config.set_llm(role, body.model_dump())
        return config.llm(role)

    @app.post("/api/settings/setup")
    def setup():
        jobs.start("setup", None, None, local.setup_env)
        return {}

    @app.get("/api/compute/runpod/gpus")
    def runpod_gpus():
        return RunPodClient().gpus()

    # ---- the UI itself

    static = resources.files("studio") / "static"

    @app.get("/{path:path}")
    def ui(path: str):
        if path.startswith("api/"):
            return JSONResponse({"error": "Not found."}, 404)
        root = static.resolve()
        file = (root / path).resolve()
        if file.is_file() and root in file.parents:
            return FileResponse(file)
        index = root / "index.html"
        if not index.is_file():
            return HTMLResponse("The interface hasn't been built. Run <code>npm run build</code> in web/.", 500)
        return FileResponse(index, headers={"Cache-Control": "no-cache"})

    return app
