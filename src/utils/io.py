"""Shared utilities: paths, config loading, JSON/CSV persistence, timing and logging."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def load_config(name: str) -> dict[str, Any]:
    """Load a YAML config from ``configs/`` (e.g. ``data``, ``training``, ``pricing``)."""
    path = CONFIG_DIR / f"{name}.yaml"
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_all_configs() -> dict[str, Any]:
    return {name: load_config(name) for name in ("data", "training", "pricing")}


def project_path(relative: str | Path) -> Path:
    path = Path(relative)
    return path if path.is_absolute() else PROJECT_ROOT / path


def ensure_dir(path: str | Path) -> Path:
    target = project_path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def save_json(payload: Any, relative: str | Path) -> Path:
    target = project_path(relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    return target


def load_json(relative: str | Path) -> Any:
    return json.loads(project_path(relative).read_text(encoding="utf-8"))


def save_table(frame: pd.DataFrame, relative: str | Path, index: bool = False) -> Path:
    target = project_path(relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=index, encoding="utf-8-sig")
    return target


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "item"):
        return obj.item()
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


class Timer:
    """Context manager recording wall-clock seconds."""

    def __init__(self) -> None:
        self.seconds: float = 0.0
        self._start = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.seconds = time.perf_counter() - self._start


def get_logger(name: str, log_file: str | Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    stream = logging.StreamHandler()
    stream.setFormatter(fmt)
    logger.addHandler(stream)
    if log_file is not None:
        target = project_path(log_file)
        target.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(target, encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    logger.propagate = False
    return logger


def banner(title: str) -> str:
    line = "=" * 78
    return f"\n{line}\n{title}\n{line}"
