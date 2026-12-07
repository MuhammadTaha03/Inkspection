"""Loads config.yaml once and exposes it as a nested dict with attribute access."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


class Cfg(dict):
    """dict with attribute access: cfg.vision.copymove.block"""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc
        return Cfg(value) if isinstance(value, dict) else value


def load_config(path: str | os.PathLike | None = None) -> Cfg:
    path = Path(path or os.environ.get("INKSPECTION_CONFIG", ROOT / "config.yaml"))
    with open(path, "r", encoding="utf-8") as fh:
        return Cfg(yaml.safe_load(fh))


CONFIG = load_config()


def path(key: str) -> Path:
    """Absolute path for one of the folders in config.paths, created on first use."""
    p = Path(CONFIG.paths[key])
    if not p.is_absolute():
        p = ROOT / p
    p.mkdir(parents=True, exist_ok=True)
    return p
