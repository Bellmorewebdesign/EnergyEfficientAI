"""Configuration loading. Configs are plain JSON so no extra dependency is needed."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_path(path: str | Path) -> Path:
    """Resolve a path relative to the project root unless it is absolute."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_json(path: str | Path) -> Any:
    with open(resolve_path(path), "r", encoding="utf-8") as fh:
        return json.load(fh)


def deep_merge(base: dict, override: dict) -> dict:
    """Return a new dict with ``override`` merged recursively into ``base``."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path = "configs/default.json", overrides: dict | None = None) -> dict:
    """Load a config file. A config may name a ``base`` config it extends.

    If ``complexity.thresholds_file`` points to an existing file (written by
    ``scripts/train.py``), its thresholds replace the inline defaults.
    """
    cfg = load_json(path)
    base = cfg.pop("base", None)
    if base:
        cfg = deep_merge(load_config(base), cfg)
    if overrides:
        cfg = deep_merge(cfg, overrides)

    thresholds_file = cfg.get("complexity", {}).get("thresholds_file")
    if thresholds_file and resolve_path(thresholds_file).exists():
        calibrated = load_json(thresholds_file)
        cfg["complexity"]["tier_thresholds"] = calibrated["tier_thresholds"]
        cfg["complexity"]["_thresholds_source"] = str(thresholds_file)
    else:
        cfg.setdefault("complexity", {})["_thresholds_source"] = "inline-defaults"
    return cfg
