"""Blind comparisons by a judge model, and the statistics drawn from them."""

import math
import random
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import db, llm
from .errors import Cancelled

WORKERS = 4
JUDGE_SYSTEM = (
    "You compare two responses to the same input. Their order is random and says nothing about their quality. "
    "Judge only what is on the page: do not reward length, and do not guess who wrote which. "
    "Score each response from 1 (poor) to 5 (excellent) on every criterion, then say which is better overall. "
    "Choose tie when a careful reader would have no real preference."
)


def schema(rubric):
    score = {"type": "integer", "enum": [1, 2, 3, 4, 5]}
    pair = {
        "type": "object",
        "properties": {"a": score, "b": score},
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    keys = [f"c{i}" for i in range(len(rubric))]  # criterion names are free text, so use safe keys
    return {
        "type": "object",
        "properties": {
            "reason": {"type": "string", "description": "One or two sentences on what decided it"},
            "scores": {
                "type": "object",
                "properties": dict.fromkeys(keys, pair),
                "required": keys,
                "additionalProperties": False,
            },
            "winner": {"type": "string", "enum": ["a", "b", "tie"]},
        },
        "required": ["reason", "scores", "winner"],
        "additionalProperties": False,
    }


def judge_one(provider, project, prompt, tuned, opponent, tuned_first):
    a, b = (tuned, opponent) if tuned_first else (opponent, tuned)
    rubric = project["rubric"]
    criteria = "\n".join(f"- c{i}, {r['name']}: {r['description']}" for i, r in enumerate(rubric))
    chat = "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in prompt)
    user = (
        f"<task>\n{project['task'] or project['name']}\n</task>\n\n<criteria>\n{criteria}\n</criteria>\n\n"
        f"<input>\n{chat}\n</input>\n\n<response_a>\n{a}\n</response_a>\n\n<response_b>\n{b}\n</response_b>"
    )
    reply = provider.json(JUDGE_SYSTEM, user, schema(rubric))
    data = reply.data
    mine, theirs = ("a", "b") if tuned_first else ("b", "a")
    try:
        scores = {
            r["name"]: {"tuned": int(data["scores"][f"c{i}"][mine]), "opponent": int(data["scores"][f"c{i}"][theirs])}
            for i, r in enumerate(rubric)
        }
        winner = {mine: "tuned", theirs: "opponent", "tie": "tie"}[data["winner"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise llm.SkipItem("The judge's reply didn't follow the format.") from exc
    return {"winner": winner, "scores": scores, "reason": str(data.get("reason", "")), "judge": reply.model}


def judge_run(ctx, project, run, provider=None):
    provider = provider or llm.provider("judge")
    rows = db.all(
        """SELECT e.id, e.prompt, e.response, t.text AS tuned, b.text AS base
           FROM examples e
           JOIN outputs t ON t.example_id = e.id AND t.run_id = ? AND t.which = 'tuned'
           LEFT JOIN outputs b ON b.example_id = e.id AND b.run_id = t.run_id AND b.which = 'base'
           ORDER BY e.id""",
        run["id"],
    )
    have = {(j["example_id"], j["opponent"]) for j in db.all("SELECT * FROM judgments WHERE run_id = ?", run["id"])}
    work = []
    for row in rows:
        for opponent, text in (("reference", row["response"]), ("base", row["base"])):
            if text is not None and (row["id"], opponent) not in have:
                work.append((row, opponent, text))
    rng = random.Random(run["id"])
    order = [rng.random() < 0.5 for _ in work]
    ctx.progress(0, len(work), "Comparing answers")

    def compare(item, tuned_first):
        if ctx.cancelled:
            raise Cancelled
        row, opponent, text = item
        # An empty answer needs no judge, and identical answers are a tie by definition.
        if row["tuned"].strip() == text.strip():
            result = {"winner": "tie", "scores": {}, "reason": "The two answers are identical.", "judge": "exact match"}
        else:
            try:
                result = judge_one(
                    provider,
                    project,
                    row["prompt"],
                    row["tuned"] or "(empty response)",
                    text or "(empty response)",
                    tuned_first,
                )
            except llm.SkipItem as exc:
                return str(exc)
        db.insert_many(
            "judgments",
            [{"run_id": run["id"], "example_id": row["id"], "opponent": opponent, **result}],
            replace=True,
        )
        return None

    with ThreadPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(compare, item, first) for item, first in zip(work, order, strict=True)]
        try:
            for future in as_completed(futures):
                if problem := future.result():
                    ctx.event("warning", message=problem)
                ctx.advance(1)
                ctx.check()
        except BaseException:
            for f in futures:
                f.cancel()
            raise


def wilson(successes: int, n: int, z: float = 1.96):
    """95% interval for a share. Stays sensible for the small counts this tool is used with."""
    if not n:
        return None
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, centre - half), min(1.0, centre + half)]


def summarize(run_id: str, split: str = "test") -> dict:
    """Results against each opponent. Only ever the test split unless asked otherwise."""
    result = {}
    for opponent in ("reference", "base"):
        rows = db.all(
            """SELECT j.* FROM judgments j JOIN examples e ON e.id = j.example_id
               WHERE j.run_id = ? AND j.opponent = ? AND e.split = ?""",
            run_id,
            opponent,
            split,
        )
        if not rows:
            continue
        n = len(rows)
        tally = {w: sum(r["winner"] == w for r in rows) for w in ("tuned", "tie", "opponent")}
        good = tally["tuned"] + tally["tie"]
        criteria = {}
        for row in rows:
            for name, s in row["scores"].items():
                c = criteria.setdefault(name, {"tuned": 0, "tie": 0, "opponent": 0, "tuned_sum": 0, "opponent_sum": 0})
                diff = s["tuned"] - s["opponent"]
                c["tuned" if diff > 0 else "opponent" if diff < 0 else "tie"] += 1
                c["tuned_sum"] += s["tuned"]
                c["opponent_sum"] += s["opponent"]
        result[opponent] = {
            "n": n,
            **tally,
            "rate": good / n,
            "interval": wilson(good, n),
            "criteria": [
                {
                    "name": name,
                    "tuned": c["tuned"],
                    "tie": c["tie"],
                    "opponent": c["opponent"],
                    "tuned_mean": c["tuned_sum"] / (c["tuned"] + c["tie"] + c["opponent"]),
                    "opponent_mean": c["opponent_sum"] / (c["tuned"] + c["tie"] + c["opponent"]),
                }
                for name, c in criteria.items()
            ],
        }
    return result


def preference_pairs(run_id: str) -> list[dict]:
    """DPO training pairs. Only from the preference split, so the test split stays unseen."""
    rows = db.all(
        """SELECT e.id, e.prompt, e.response, o.text AS tuned, j.winner
           FROM judgments j
           JOIN examples e ON e.id = j.example_id
           JOIN outputs o ON o.run_id = j.run_id AND o.example_id = e.id AND o.which = 'tuned'
           WHERE j.run_id = ? AND j.opponent = 'reference' AND e.split = 'preference' AND j.winner != 'tie'
           ORDER BY e.id""",
        run_id,
    )
    pairs = []
    for r in rows:
        chosen, rejected = (r["tuned"], r["response"]) if r["winner"] == "tuned" else (r["response"], r["tuned"])
        if chosen.strip() and rejected.strip():
            pairs.append({"id": r["id"], "prompt": r["prompt"], "chosen": chosen, "rejected": rejected})
    return pairs
