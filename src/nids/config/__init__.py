"""Configuration loading utilities for NIDS."""

import os
from pathlib import Path
from typing import Any

import yaml

_ENV_ROOT = os.environ.get("NIDS_PROJECT_ROOT")
if _ENV_ROOT:
    PROJECT_ROOT = Path(_ENV_ROOT).resolve()
elif (Path.cwd() / "configs").is_dir():
    PROJECT_ROOT = Path.cwd().resolve()
else:
    PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file relative to project root or absolute path."""
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping in config {path}, got {type(data).__name__}")
    return data


def resolve_project_path(path_like: str | Path) -> Path:
    """Resolve a path relative to the project root unless already absolute."""
    path = Path(path_like)
    return path if path.is_absolute() else PROJECT_ROOT / path
