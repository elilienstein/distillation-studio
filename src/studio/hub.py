"""Finding models: Hugging Face search, models already on this computer, and size estimates."""

import json
import os
from pathlib import Path

import httpx

from . import config, db
from .errors import StudioError

API = "https://huggingface.co/api/models"
# Weights already converted to a form this training stack can't fine-tune.
CONVERTED = {"mlx", "awq", "gptq", "fp8", "exl2", "compressed-tensors", "bitsandbytes"}


def _client():
    token = config.get_secret("huggingface")
    return httpx.Client(timeout=20, headers={"Authorization": f"Bearer {token}"} if token else {})


def _shape(m):
    tags = set(m.get("tags") or [])
    params = (m.get("safetensors") or {}).get("total")
    license_ = next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), None)
    problem = None
    if bad := CONVERTED & {t.lower() for t in tags}:
        problem = f"Already converted ({sorted(bad)[0]}); use the original model"
    elif not params or "gguf" in tags and "safetensors" not in tags:
        problem = "No safetensors weights, so it can't be fine-tuned here"  # GGUF or ONNX extras are fine
    return {
        "id": m["id"],
        "params": params,
        "downloads": m.get("downloads", 0),
        "license": license_,
        "gated": bool(m.get("gated")),
        "chat": "conversational" in tags,
        "problem": problem,
        "memory_gb": estimate_memory(params) if params else None,
    }


def search(query: str, max_params_b: float | None = None) -> list[dict]:
    params = [
        ("search", query),
        ("pipeline_tag", "text-generation"),
        ("library", "transformers"),
        ("sort", "downloads"),
        ("limit", "60"),
    ] + [("expand[]", x) for x in ("safetensors", "downloads", "gated", "tags")]
    try:
        with _client() as c:
            res = c.get(API, params=params)
            res.raise_for_status()
            models = [_shape(m) for m in res.json()]
    except (httpx.HTTPError, ValueError) as exc:
        raise StudioError("Could not search Hugging Face. Check your connection.") from exc
    if max_params_b:
        models = [m for m in models if m["params"] and m["params"] <= max_params_b * 1e9]
    models.sort(key=lambda m: m["problem"] is not None)  # stable: keeps download order within each half
    return models[:30]


def describe(repo_id: str) -> dict:
    try:
        with _client() as c:
            fields = ("safetensors", "downloads", "gated", "tags")
            res = c.get(f"{API}/{repo_id}", params=[("expand[]", x) for x in fields])
    except httpx.HTTPError as exc:
        raise StudioError("Could not reach Hugging Face.") from exc
    if res.status_code in (401, 404):
        raise StudioError(f"Hugging Face has no public model called {repo_id}, or it needs a token.")
    if res.status_code >= 400:
        raise StudioError(f"Hugging Face returned an error ({res.status_code}).")
    return _shape(res.json())


def estimate_memory(params: float, four_bit: bool = True) -> float:
    """Rough GPU memory in GB for LoRA training at batch size 2 and about 1,000 tokens.

    A guide for choosing hardware, not a guarantee: long inputs and large batches need more.
    """
    billions = params / 1e9
    weights = billions * (0.6 if four_bit else 2.1)
    return round(weights + 2.0 + 0.35 * billions, 1)


def _folder_info(path: Path) -> dict | None:
    cfg = path / "config.json"
    weights = list(path.glob("*.safetensors"))
    if not cfg.is_file() or not weights:
        return None
    try:
        meta = json.loads(cfg.read_text())
    except (OSError, ValueError):
        return None
    size = sum(w.stat().st_size for w in weights)
    dtype = str(meta.get("dtype") or meta.get("torch_dtype") or "")
    params = size / (4 if "32" in dtype else 2)
    return {
        "id": str(path),
        "params": params,
        "size_bytes": size,
        "chat": None,
        "license": None,
        "gated": False,
        "downloads": None,
        "memory_gb": estimate_memory(params),
        "problem": "This model is already quantized; use the original weights"
        if "quantization_config" in meta
        else None,
    }


def check_folder(raw: str) -> dict:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        raise StudioError("Give the full path to the model folder.")
    if path.is_file() and path.suffix == ".gguf":
        raise StudioError("GGUF files can't be fine-tuned. Use the original safetensors version of this model.")
    if (path / "adapter_config.json").is_file() and not (path / "config.json").is_file():
        raise StudioError("This folder holds a LoRA adapter, not a full model. Merge it into its base model first.")
    info = _folder_info(path) if path.is_dir() else None
    if not info:
        raise StudioError("No model found there. The folder needs a config.json and .safetensors files.")
    return info


def add_folder(raw: str) -> dict:
    info = check_folder(raw)
    saved = db.get_setting("model_folders", [])
    if info["id"] not in saved:
        db.set_setting("model_folders", [*saved, info["id"]])
    return info


def local_models() -> dict:
    """Folders the user added, plus full models already in the Hugging Face cache."""
    folders = [info for p in db.get_setting("model_folders", []) if (info := _folder_info(Path(p)))]
    root = (
        os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser() / "hub"
    )
    cached = []
    for repo in sorted(Path(root).glob("models--*")):
        info = next((i for s in repo.glob("snapshots/*") if (i := _folder_info(s))), None)
        if info:
            cached.append({**info, "id": repo.name.removeprefix("models--").replace("--", "/")})
    return {"folders": folders, "cached": cached}
