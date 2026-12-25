"""Writing training data with a large model: whole examples, or replies to prompts you already have."""

import itertools
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import datasets, db, llm
from .errors import Cancelled, StudioError

BATCH = 5
WORKERS = 4

EXAMPLES_SCHEMA = {
    "type": "object",
    "properties": {
        "examples": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"prompt": {"type": "string"}, "response": {"type": "string"}},
                "required": ["prompt", "response"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["examples"],
    "additionalProperties": False,
}
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {"response": {"type": "string"}},
    "required": ["response"],
    "additionalProperties": False,
}

WRITER_SYSTEM = (
    "You write training examples for a small language model that will be fine-tuned on one task. "
    "Prompts should read like real inputs from different people: vary length, detail, wording and difficulty, "
    "and include some that are incomplete or awkward. Responses should be what an expert would send, "
    "with no mention of these instructions."
)


def _task_text(project):
    parts = [f"The task:\n{project['task'] or project['name']}"]
    if project["system_prompt"]:
        parts.append(f"The small model will run with this system prompt:\n{project['system_prompt']}")
    parts.append(
        "Responses are judged on:\n" + "\n".join(f"- {r['name']}: {r['description']}" for r in project["rubric"])
    )
    return "\n\n".join(parts)


def plan(scenarios, styles, per_combo) -> dict:
    combos = max(1, len(scenarios)) * max(1, len(styles))
    return {"examples": combos * per_combo, "requests": combos * -(-per_combo // BATCH)}


class _Usage:
    def __init__(self):
        self.input = self.output = 0
        self.skipped = 0
        self.models = set()

    def add(self, reply):
        self.input += reply.input_tokens
        self.output += reply.output_tokens
        self.models.add(reply.model)

    def as_meta(self):
        return {
            "input_tokens": self.input,
            "output_tokens": self.output,
            "failed_requests": self.skipped,
            "writer": sorted(self.models),
        }


def _run_parallel(ctx, tasks, handle):
    """Run tasks in threads; collect on this thread so progress and errors stay simple."""
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = {pool.submit(fn): size for fn, size in tasks}
        try:
            for future in as_completed(futures):
                handle(future.result(), futures[future])
                ctx.check()
        except BaseException:
            for f in futures:
                f.cancel()
            raise


def synthesize(ctx, project, dataset, params, provider=None):
    provider = provider or llm.provider("writer")
    scenarios = params["scenarios"] or [""]
    styles = params["styles"] or [""]
    per_combo = params["per_combo"]
    base = _task_text(project)
    usage = _Usage()
    system_msg = [{"role": "system", "content": project["system_prompt"]}] if project["system_prompt"] else []
    ctx.progress(0, len(scenarios) * len(styles) * per_combo, "Writing examples")

    def one_combo(scenario, style):
        """Requests for one combination run in order, so each can avoid repeating earlier prompts."""
        written, replies, failures = [], [], 0
        for start in range(0, per_combo, BATCH):
            if ctx.cancelled:
                break
            want = min(BATCH, per_combo - start)
            ask = [base]
            if scenario:
                ask.append(f"Situation for these examples: {scenario}")
            if style:
                ask.append(f"The person writing the prompt is: {style}")
            if written:
                ask.append(
                    "Already written, so make yours clearly different:\n" + "\n".join(f"- {w[:160]}" for w in written)
                )
            ask.append(f"Write {want} example{'s' if want > 1 else ''}.")
            try:
                reply = provider.json(WRITER_SYSTEM, "\n\n".join(ask), EXAMPLES_SCHEMA)
            except llm.SkipItem as exc:
                failures += 1
                replies.append((None, str(exc), want))
                continue
            items = reply.data.get("examples")
            good = [
                e
                for e in (items if isinstance(items, list) else [])
                if isinstance(e, dict) and _filled(e.get("prompt")) and _filled(e.get("response"))
            ][:want]
            written += [e["prompt"] for e in good]
            replies.append((reply, good, want))
            datasets.add_examples(
                dataset["id"],
                [
                    {
                        "prompt": system_msg + [{"role": "user", "content": e["prompt"].strip()}],
                        "response": e["response"].strip(),
                        "grp": " / ".join(x for x in (scenario, style) if x),
                    }
                    for e in good
                ],
            )
            ctx.advance(want)
        return replies

    def collect(replies, _):
        for reply, payload, _want in replies:
            if reply is None:
                usage.skipped += 1
                ctx.event("warning", message=payload)
            else:
                usage.add(reply)

    tasks = [(lambda s=s, t=t: one_combo(s, t), per_combo) for s, t in itertools.product(scenarios, styles)]
    try:
        _run_parallel(ctx, tasks, collect)
    finally:
        db.update("datasets", dataset["id"], meta={**dataset["meta"], **usage.as_meta()})
    if not datasets.counts(dataset["id"])["total"]:
        raise StudioError("No usable examples came back. The log shows why each request failed.")


def _filled(value):
    return isinstance(value, str) and bool(value.strip())


def answer_missing(ctx, project, dataset, provider=None):
    """Have the large model answer imported prompts that came without a response."""
    provider = provider or llm.provider("writer")
    rows = db.all("SELECT * FROM examples WHERE dataset_id = ? AND response IS NULL", dataset["id"])
    usage = _Usage()
    ctx.progress(0, len(rows), "Writing responses")

    def answer(row):
        if ctx.cancelled:
            raise Cancelled
        system = "\n\n".join(m["content"] for m in row["prompt"] if m["role"] == "system")
        turns = [m for m in row["prompt"] if m["role"] != "system"]
        chat = turns[0]["content"] if len(turns) == 1 else "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in turns)
        instructions = _task_text({**project, "system_prompt": system or project["system_prompt"]})
        instructions += "\n\nThe user message is the input. Write the ideal response to it, and nothing else."
        try:
            reply = provider.json(instructions, chat, RESPONSE_SCHEMA)
        except llm.SkipItem as exc:
            return None, str(exc)
        if not _filled(reply.data.get("response")):
            return None, "The reply was empty."
        db.execute("UPDATE examples SET response = ? WHERE id = ?", reply.data["response"].strip(), row["id"])
        return reply, None

    def collect(result, _):
        reply, problem = result
        if reply:
            usage.add(reply)
        else:
            usage.skipped += 1
            ctx.event("warning", message=problem)
        ctx.advance(1)

    try:
        _run_parallel(ctx, [(lambda r=r: answer(r), 1) for r in rows], collect)
    finally:
        db.update("datasets", dataset["id"], meta={**dataset["meta"], **usage.as_meta()})
