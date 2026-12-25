"""Bringing data in, and splitting it so that nothing is ever scored on what it learned from."""

import csv
import io
import json
import random
import re
import time
from collections import defaultdict

from . import db, paths
from .errors import StudioError

PROMPT_NAMES = ["prompt", "instruction", "question", "input", "query", "user", "request"]
RESPONSE_NAMES = ["response", "output", "answer", "completion", "assistant", "reply", "target"]
CHAT_NAMES = ["messages", "conversations", "conversation"]
GROUP_NAMES = ["scenario", "category", "topic", "type", "label"]
SPLITS = ("train", "preference", "test")
MAX_UPLOAD = 200 * 1024 * 1024
_ROLES = {"human": "user", "gpt": "assistant", "bot": "assistant", "model": "assistant"}


def parse_rows(filename: str, raw: bytes) -> list[dict]:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise StudioError("This file isn't UTF-8 text. Export it as UTF-8 CSV or JSONL and try again.") from exc
    name = filename.lower()
    if name.endswith((".csv", ".tsv")):
        csv.field_size_limit(10**8)
        rows = list(csv.DictReader(io.StringIO(text, newline=""), delimiter="\t" if name.endswith(".tsv") else ","))
        for row in rows:
            row.pop(None, None)  # cells beyond the header
    elif name.endswith((".jsonl", ".ndjson", ".json")):
        rows = _parse_json_rows(text, lines=not name.endswith(".json"))
    else:
        raise StudioError("Use a .csv, .tsv, .json or .jsonl file.")
    rows = [r for r in rows if isinstance(r, dict) and r]
    if not rows:
        raise StudioError("No rows were found in this file.")
    return rows


def _parse_json_rows(text, lines):
    if not lines:
        try:
            value = json.loads(text)
            if isinstance(value, dict):
                value = next((v for v in value.values() if isinstance(v, list)), [value])
            return value if isinstance(value, list) else []
        except json.JSONDecodeError:
            pass  # many ".json" exports are really one object per line
    rows = []
    for number, line in enumerate(text.split("\n"), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise StudioError(f"Line {number} is not valid JSON.") from exc
    return rows


def _columns(rows):
    seen = {}
    for row in rows[:200]:
        seen.update(dict.fromkeys(row))
    return list(seen)


def _guess(columns, names):
    lower = {c.lower().strip(): c for c in columns}
    return next((lower[n] for n in names if n in lower), None)


def preview(filename: str, raw: bytes) -> dict:
    rows = parse_rows(filename, raw)
    columns = _columns(rows)
    folder = paths.home() / "uploads"
    folder.mkdir(exist_ok=True)
    for old in folder.iterdir():  # abandoned previews
        if time.time() - old.stat().st_mtime > 86400:
            old.unlink()
    token = db.new_id()
    (folder / f"{token}.json").write_text(json.dumps(rows))
    chat = _guess(columns, CHAT_NAMES)
    return {
        "upload_id": token,
        "columns": columns,
        "count": len(rows),
        "rows": [{c: _short(r.get(c)) for c in columns} for r in rows[:5]],
        "guess": {
            "chat": chat,
            "prompt": None if chat else _guess(columns, PROMPT_NAMES),
            "response": None if chat else _guess(columns, RESPONSE_NAMES),
            "system": _guess(columns, ["system", "system_prompt"]),
            "group": _guess(columns, GROUP_NAMES),
        },
    }


def _short(value):
    text = value if isinstance(value, str) else "" if value is None else json.dumps(value, ensure_ascii=False)
    return text[:300] + ("…" if len(text) > 300 else "")


def _text(value):
    if value is None:
        return ""
    return (value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)).strip()


def _from_chat(value):
    """Split a conversation into (everything before, last assistant reply)."""
    if isinstance(value, str):
        value = json.loads(value)
    turns = []
    for m in value:
        role = m.get("role") or m.get("from")
        content = m.get("content", m.get("value"))
        if isinstance(content, list):
            content = "\n".join(p.get("text", "") for p in content if p.get("type") == "text")
        if content and content.strip():
            turns.append({"role": _ROLES.get(role, role), "content": content.strip()})
    if any(t["role"] not in ("system", "user", "assistant") for t in turns):
        raise ValueError("unsupported role")
    response = None
    if turns and turns[-1]["role"] == "assistant":
        response = turns.pop()["content"]
    if not turns or turns[-1]["role"] != "user":
        raise ValueError("no user turn before the reply")
    return turns, response


def import_rows(project_id: str, name: str, upload_id: str, mapping: dict) -> dict:
    path = paths.home() / "uploads" / f"{re.sub(r'[^a-f0-9]', '', upload_id)}.json"
    if not path.exists():
        raise StudioError("This upload has expired. Choose the file again.")
    if not mapping.get("chat") and not mapping.get("prompt"):
        raise StudioError("Pick the column that holds the prompts.")
    system_default = db.one("SELECT system_prompt FROM projects WHERE id = ?", project_id)["system_prompt"]
    examples, skipped, seen, duplicates = [], 0, set(), 0
    for row in json.loads(path.read_text()):
        try:
            if mapping.get("chat"):
                prompt, response = _from_chat(row.get(mapping["chat"]))
            else:
                user = _text(row.get(mapping["prompt"]))
                if not user:
                    raise ValueError("empty prompt")
                prompt = [{"role": "user", "content": user}]
                response = _text(row.get(mapping["response"])) or None if mapping.get("response") else None
        except (ValueError, TypeError, AttributeError):
            skipped += 1
            continue
        system = _text(row.get(mapping["system"])) if mapping.get("system") else ""
        system = system or system_default
        if system and prompt[0]["role"] != "system":
            prompt.insert(0, {"role": "system", "content": system})
        key = json.dumps([prompt, response])
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        group = _text(row.get(mapping["group"])) if mapping.get("group") else ""
        examples.append({"prompt": prompt, "response": response, "grp": group[:200]})
    if not examples:
        raise StudioError("No usable rows with this choice of columns.")
    dataset = create(project_id, name, "imported", {"skipped": skipped, "duplicates": duplicates})
    add_examples(dataset["id"], examples)
    path.unlink()
    return dataset


def create(project_id, name, source, meta) -> dict:
    return db.insert(
        "datasets", id=db.new_id(), project_id=project_id, name=name, source=source, meta=meta, created=time.time()
    )


def add_examples(dataset_id, examples):
    db.insert_many(
        "examples",
        [
            {"dataset_id": dataset_id, "prompt": e["prompt"], "response": e["response"], "grp": e.get("grp", "")}
            for e in examples
        ],
    )


def prompt_key(messages) -> str:
    """Same question, ignoring case and spacing. Used to keep repeats out of different splits."""
    text = " ".join(f"{m['role']}:{m['content']}" for m in messages if m["role"] != "system")
    return re.sub(r"\s+", " ", text).strip().lower()


def split(dataset_id: str, preference: float, test: float, seed: int = 42) -> dict:
    if preference < 0 or test <= 0 or preference + test >= 0.9:
        raise StudioError("Keep a test share above 0% and leave at least 10% for training.")
    if db.scalar("SELECT COUNT(*) FROM runs WHERE dataset_id = ?", dataset_id):
        raise StudioError(
            "This dataset already has training runs. Splitting again would let models be tested on "
            "examples they were trained on. Import the data as a new dataset instead."
        )
    rows = db.all("SELECT id, prompt, grp FROM examples WHERE dataset_id = ? AND response IS NOT NULL", dataset_id)
    if len(rows) < 10:
        raise StudioError("At least 10 examples with responses are needed before splitting.")

    # Examples that share a prompt move together, otherwise a test answer could be memorised in training.
    by_prompt = defaultdict(list)
    for row in rows:
        by_prompt[prompt_key(row["prompt"])].append(row)
    strata = defaultdict(list)
    for members in by_prompt.values():
        strata[members[0]["grp"]].append([m["id"] for m in members])

    # Shuffle inside each group, then deal by position, so small groups still reach every split overall.
    rng = random.Random(seed)
    placed = []
    for key in sorted(strata):
        units = strata[key]
        rng.shuffle(units)
        offset = rng.random()
        placed += [((i + offset) / len(units), unit) for i, unit in enumerate(units)]
    placed.sort(key=lambda p: p[0])
    total = len(placed)
    n_test = max(1, round(total * test))
    n_pref = round(total * preference) if preference else 0
    if n_test + n_pref >= total:
        raise StudioError("There are too few different prompts for these shares.")
    assignment = {}
    for i, (_, unit) in enumerate(placed):
        name = "test" if i < n_test else "preference" if i < n_test + n_pref else "train"
        for example_id in unit:
            assignment[example_id] = name
    with db.connect() as con:
        con.execute("UPDATE examples SET split = NULL WHERE dataset_id = ?", (dataset_id,))
        con.executemany("UPDATE examples SET split = ? WHERE id = ?", [(s, i) for i, s in assignment.items()])
    return counts(dataset_id)


def counts(dataset_id) -> dict:
    result = {"total": 0, "missing": 0, "unsplit": 0, **dict.fromkeys(SPLITS, 0)}
    rows = db.all(
        "SELECT split, response IS NULL AS missing, COUNT(*) AS n FROM examples WHERE dataset_id = ? GROUP BY 1, 2",
        dataset_id,
    )
    for row in rows:
        result["total"] += row["n"]
        if row["missing"]:
            result["missing"] += row["n"]
        else:
            result[row["split"] or "unsplit"] += row["n"]
    return result


def leaked_prompts(dataset_id: str, parent_id: str | None) -> int:
    """How many of this dataset's test prompts an ancestor run has already been trained on."""
    if not parent_id:
        return 0
    test = {
        prompt_key(r["prompt"])
        for r in db.all("SELECT prompt FROM examples WHERE dataset_id = ? AND split = 'test'", dataset_id)
    }
    trained, run_id = set(), parent_id
    while run_id:
        run = db.one("SELECT * FROM runs WHERE id = ?", run_id)
        used = "preference" if run["method"] == "dpo" else "train"
        rows = db.all("SELECT prompt FROM examples WHERE dataset_id = ? AND split = ?", run["dataset_id"], used)
        trained |= {prompt_key(r["prompt"]) for r in rows}
        run_id = run["parent_id"]
    return len(test & trained)
