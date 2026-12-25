"""Where the studio keeps its data. Override with STUDIO_HOME."""

import os
from pathlib import Path

from platformdirs import user_data_dir


def home() -> Path:
    root = Path(os.environ.get("STUDIO_HOME") or user_data_dir("distillation-studio", appauthor=False))
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    return root


def run_dir(run_id: str) -> Path:
    return home() / "runs" / run_id


def train_env() -> Path:
    """Virtual environment holding torch and the training libraries, separate from the app's own."""
    return Path(os.environ.get("STUDIO_TRAIN_ENV") or home() / "train-env")


def train_python() -> Path:
    return train_env() / "bin" / "python"
