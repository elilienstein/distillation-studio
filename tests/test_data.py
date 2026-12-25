import json

import pytest
from conftest import make_dataset, make_run

from studio import datasets, db
from studio.errors import StudioError


def load(name, raw, project, **mapping):
    p = datasets.preview(name, raw.encode())
    return p, datasets.import_rows("p1", "x", p["upload_id"], {**p["guess"], **mapping})


def test_csv_import_guesses_columns_and_counts_problems(project):
    raw = "Question,Answer,Category\nhi,hello,a\nhi,hello,a\n,orphan,b\nbye,,b\n"
    p, d = load("x.csv", raw, project)
    assert p["guess"]["prompt"] == "Question" and p["guess"]["response"] == "Answer"
    assert d["meta"] == {"skipped": 1, "duplicates": 1}
    rows = db.all("SELECT * FROM examples ORDER BY id")
    assert rows[0]["prompt"] == [{"role": "system", "content": "Be kind."}, {"role": "user", "content": "hi"}]
    assert rows[1]["response"] is None
    assert datasets.counts(d["id"])["missing"] == 1


def test_chat_formats(project):
    rows = [
        {
            "messages": [
                {"role": "system", "content": "S"},
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": "b"},
                {"role": "user", "content": "c"},
                {"role": "assistant", "content": "d"},
            ]
        },
        {"messages": [{"from": "human", "value": "q"}, {"from": "gpt", "value": "r"}]},
        {"messages": [{"role": "assistant", "content": "no user"}]},
        {"messages": "not json"},
    ]
    _, d = load("x.jsonl", "\n".join(map(json.dumps, rows)), project)
    got = db.all("SELECT * FROM examples ORDER BY id")
    assert [m["role"] for m in got[0]["prompt"]] == ["system", "user", "assistant", "user"]
    assert got[0]["response"] == "d" and got[1]["response"] == "r"
    assert d["meta"]["skipped"] == 2


def test_bad_files_explain_themselves():
    for name, raw, words in [
        ("x.pdf", b"x", "Use a .csv"),
        ("x.jsonl", b"{}\n{bad", "Line 2"),
        ("x.csv", b"a,b\n", "No rows"),
        ("x.csv", b"\xff\xfe\x00", "UTF-8"),
    ]:
        with pytest.raises(StudioError, match=words):
            datasets.preview(name, raw)


def test_split_never_separates_repeated_prompts(project):
    make_dataset(100, prompt=lambda i: f"Question  {i // 4}" if i % 2 else f"question {i // 4}")
    counts = datasets.split("d1", 0.2, 0.2)
    assert counts["test"] == counts["preference"] == 20 and counts["train"] == 60
    where = {}
    for r in db.all("SELECT * FROM examples"):
        where.setdefault(datasets.prompt_key(r["prompt"]), set()).add(r["split"])
    assert all(len(s) == 1 for s in where.values())


def test_split_keeps_groups_balanced_and_repeats_exactly(project):
    make_dataset(100)
    datasets.split("d1", 0.2, 0.2)
    first = db.all("SELECT id, split FROM examples ORDER BY id")
    groups = [r["grp"] for r in db.all("SELECT grp FROM examples WHERE split = 'test'")]
    assert 8 <= groups.count("a") <= 12
    datasets.split("d1", 0.2, 0.2)
    assert first == db.all("SELECT id, split FROM examples ORDER BY id")


def test_split_is_locked_once_used(project):
    make_dataset()
    datasets.split("d1", 0.2, 0.2)
    make_run()
    with pytest.raises(StudioError, match="already has training runs"):
        datasets.split("d1", 0.2, 0.3)


def test_leak_across_datasets_is_found(project):
    make_dataset(40, "d1")
    make_dataset(40, "d2")
    for d, split in (("d1", "train"), ("d2", "test")):
        db.execute("UPDATE examples SET split = ? WHERE dataset_id = ?", split, d)
    make_run("r1", "d1")
    assert datasets.leaked_prompts("d2", "r1") == 40
    assert datasets.leaked_prompts("d2", None) == 0
