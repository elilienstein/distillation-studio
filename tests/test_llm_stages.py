import json
import re

import anthropic
import httpx
import pytest
from conftest import make_dataset, make_run

from studio import datasets, db, generate, judge, llm
from studio.errors import StudioError


class FakeProvider:
    def __init__(self, fn):
        self.fn, self.calls = fn, []

    def json(self, system, user, schema, max_tokens=0):
        self.calls.append((system, user, schema))
        return llm.Reply(self.fn(user, schema), "fake", 10, 5)


def longer_wins(user, schema):
    """A judge that is consistent about the text, so any position mix-up shows in the result."""
    a, b = (re.search(rf"<response_{x}>\n(.*?)\n</response_{x}>", user, re.S)[1] for x in "ab")
    pick = "tie" if len(a) == len(b) else "a" if len(a) > len(b) else "b"
    scores = {
        k: {"a": 5 if pick == "a" else 2, "b": 5 if pick == "b" else 2}
        for k in schema["properties"]["scores"]["required"]
    }
    return {"winner": pick, "scores": scores, "reason": "length"}


def judged_run(ctx, project, n=40):
    make_dataset(n)
    datasets.split("d1", 0.25, 0.25)
    run = make_run()
    outs = []
    for e in db.all("SELECT * FROM examples WHERE split != 'train'"):
        tuned = e["response"] + " with much more" if e["id"] % 4 else "x"
        outs.append({"run_id": "r1", "example_id": e["id"], "which": "tuned", "text": tuned})
        if e["split"] == "test":
            outs.append({"run_id": "r1", "example_id": e["id"], "which": "base", "text": tuned})
    db.insert_many("outputs", outs)
    provider = FakeProvider(longer_wins)
    judge.judge_run(ctx, project, run, provider)
    return run, provider


def test_judging_is_blind_and_maps_back_to_the_right_side(ctx, project):
    _, provider = judged_run(ctx, project)
    for j in db.all("SELECT * FROM judgments WHERE opponent = 'reference'"):
        tuned_is_longer = bool(j["example_id"] % 4)
        assert j["winner"] == ("tuned" if tuned_is_longer else "opponent")
        assert j["scores"]["Tone"] == ({"tuned": 5, "opponent": 2} if tuned_is_longer else {"tuned": 2, "opponent": 5})
    firsts = ["much more" in re.search(r"<response_a>\n(.*?)\n", u)[1] for _, u, _ in provider.calls]
    assert True in firsts and False in firsts
    assert not any("tuned" in u or "reference" in u for _, u, _ in provider.calls)


def test_results_use_only_test_examples_and_identical_answers_tie(ctx, project):
    judged_run(ctx, project)
    s = judge.summarize("r1")
    assert s["reference"]["n"] == 10 and s["base"] == {**s["base"], "n": 10, "tie": 10, "rate": 1.0}
    low, high = s["reference"]["interval"]
    assert 0 <= low < s["reference"]["rate"] < high <= 1


def test_preference_pairs_never_touch_the_test_set(ctx, project):
    judged_run(ctx, project)
    pairs = judge.preference_pairs("r1")
    split = {r["id"]: r["split"] for r in db.all("SELECT id, split FROM examples")}
    assert len(pairs) == 10 and {split[p["id"]] for p in pairs} == {"preference"}
    assert all(len(p["chosen"]) > len(p["rejected"]) for p in pairs)


def test_judging_resumes_without_repeating(ctx, project):
    run, _ = judged_run(ctx, project)
    db.execute("DELETE FROM judgments WHERE rowid IN (SELECT rowid FROM judgments WHERE opponent='reference' LIMIT 3)")
    again = FakeProvider(longer_wins)
    judge.judge_run(ctx, project, run, again)
    assert len(again.calls) == 3


def test_wilson():
    assert judge.wilson(0, 0) is None
    low, high = judge.wilson(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-3) and high == pytest.approx(0.7634, abs=1e-3)


def test_generation_batches_and_survives_a_bad_reply(ctx, project):
    count = iter(range(1000))

    def write(user, _):
        if "refund" in user and "Already" not in user:
            raise llm.SkipItem("declined")
        want = int(re.search(r"Write (\d+)", user)[1])
        return {"examples": [{"prompt": f"p{next(count)}", "response": "r"} for _ in range(want)] + [{"prompt": ""}]}

    d = datasets.create("p1", "g", "generated", {})
    params = {"scenarios": ["shipping", "refund"], "styles": ["angry"], "per_combo": 7}
    generate.synthesize(ctx, project, d, params, FakeProvider(write))
    assert datasets.counts(d["id"])["total"] == 7
    meta = db.one("SELECT meta FROM datasets")["meta"]
    assert meta["failed_requests"] == 2 and meta["output_tokens"] == 10
    assert db.one("SELECT grp FROM examples")["grp"] == "shipping / angry"


def test_answering_imported_prompts(ctx, project):
    make_dataset(12)
    db.execute("UPDATE examples SET response = NULL WHERE id > 4")
    provider = FakeProvider(lambda u, _: {"response": f"re: {u}"})
    generate.answer_missing(ctx, project, db.one("SELECT * FROM datasets"), provider)
    assert datasets.counts("d1")["missing"] == 0 and len(provider.calls) == 8
    assert db.one("SELECT response FROM examples WHERE id = 5")["response"] == "re: question 4"


def test_parse_json_tolerates_wrapping():
    assert llm.parse_json('<think>{"no":1}</think>Sure:\n```json\n{"a": "}"}\n```') == {"a": "}"}
    for bad in ("nothing", '{"a": '):
        with pytest.raises(llm.SkipItem):
            llm.parse_json(bad)


def claude(status, body, model="claude-opus-5-6"):
    import httpx2

    seen = []

    def handler(request):
        seen.append(request)
        return httpx2.Response(status, json=body)

    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    return llm.ClaudeProvider(model, anthropic.Anthropic(api_key="k", max_retries=0, http_client=http)), seen


def message(**over):
    return {
        "id": "m",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-6",
        "stop_sequence": None,
        "content": [{"type": "text", "text": '{"response": "hi"}'}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 3, "output_tokens": 4},
        **over,
    }


def test_claude_request_and_reply():
    provider, seen = claude(200, message())
    assert provider.json("s", "u", generate.RESPONSE_SCHEMA).data == {"response": "hi"}
    sent = json.loads(seen[0].content)
    assert sent["output_config"]["format"]["type"] == "json_schema" and sent["fallbacks"] == "default"
    assert "temperature" not in sent and "thinking" not in sent
    haiku, seen = claude(200, message(), "claude-haiku-5-5")
    haiku.json("s", "u", generate.RESPONSE_SCHEMA)
    assert "fallbacks" not in json.loads(seen[0].content)


def test_claude_problems():
    error = {"type": "error", "error": {"type": "authentication_error", "message": "bad"}}
    with pytest.raises(StudioError, match="rejected the API key"):
        claude(401, error)[0].json("s", "u", {})
    with pytest.raises(llm.SkipItem):
        claude(200, message(stop_reason="refusal", content=[]))[0].json("s", "u", {})
    with pytest.raises(StudioError, match="No Anthropic credentials"):
        llm.ClaudeProvider("claude-opus-5-6").json("s", "u", generate.RESPONSE_SCHEMA)


def test_open_model_server():
    ok = httpx.MockTransport(lambda r: httpx.Response(200, json={"choices": [{"message": {"content": '{"a":1}'}}]}))
    assert llm.OpenAICompatibleProvider("m", "http://x/v1", ok).json("s", "u", {}).data == {"a": 1}
    bad = httpx.MockTransport(lambda r: httpx.Response(404, text="no such model"))
    with pytest.raises(StudioError, match="no such model"):
        llm.OpenAICompatibleProvider("m", "http://x/v1", bad).json("s", "u", {})
