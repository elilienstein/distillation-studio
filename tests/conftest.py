import pytest

from studio import db, jobs


@pytest.fixture(autouse=True)
def studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_HOME", str(tmp_path / "home"))
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "RUNPOD_API_KEY", "HF_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    db.init()
    return tmp_path / "home"


@pytest.fixture
def project():
    return db.insert(
        "projects",
        id="p1",
        name="Support",
        task="Answer customer emails",
        system_prompt="Be kind.",
        rubric=[{"name": "Accuracy", "description": "Right"}, {"name": "Tone", "description": "Kind"}],
        created=1.0,
    )


@pytest.fixture
def ctx():
    db.insert("jobs", id="j1", kind="test", status="running", created=1.0)
    return jobs.Context("j1")


def make_dataset(n=40, dataset_id="d1", prompt=lambda i: f"question {i}"):
    from studio import datasets

    db.insert("datasets", id=dataset_id, project_id="p1", name="d", source="imported", created=1.0)
    datasets.add_examples(
        dataset_id,
        [
            {"prompt": [{"role": "user", "content": prompt(i)}], "response": f"answer {i}", "grp": "ab"[i % 2]}
            for i in range(n)
        ],
    )
    return dataset_id


def make_run(run_id="r1", dataset_id="d1", method="sft", parent_id=None, compute=None, **params):
    base = {"epochs": 1, "auto_judge": False, "include_base": True}
    return db.insert(
        "runs",
        id=run_id,
        project_id="p1",
        dataset_id=dataset_id,
        parent_id=parent_id,
        name=run_id,
        method=method,
        base_model="org/model",
        params={**base, **params},
        compute=compute or {"kind": "local"},
        created=1.0,
    )
