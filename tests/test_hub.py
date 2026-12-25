import json

import pytest

from studio import hub
from studio.errors import StudioError


def test_only_untrainable_repos_are_ruled_out():
    def problem(tags, total=1e9):
        return hub._shape({"id": "a/b", "tags": tags, "safetensors": {"total": total}})["problem"]

    assert problem(["safetensors", "onnx", "gguf"]) is None  # extra formats beside the real weights
    assert "converted" in problem(["safetensors", "awq"])
    assert "safetensors" in problem(["gguf"], None)


def test_folders(tmp_path):
    with pytest.raises(StudioError, match="full path"):
        hub.check_folder("models/x")
    with pytest.raises(StudioError, match="No model found"):
        hub.check_folder(str(tmp_path))
    (tmp_path / "adapter_config.json").write_text("{}")
    with pytest.raises(StudioError, match="LoRA adapter"):
        hub.check_folder(str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps({"dtype": "bfloat16"}))
    (tmp_path / "model.safetensors").write_bytes(b"0" * 2000)
    assert hub.add_folder(str(tmp_path))["params"] == 1000
    assert [m["id"] for m in hub.local_models()["folders"]] == [str(tmp_path)]
