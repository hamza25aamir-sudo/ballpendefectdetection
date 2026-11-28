"""Tiny YAML config loader. We avoid Hydra/OmegaConf to keep deps light."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Config:
    raw: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)


def load_config(path: str | Path) -> Config:
    with open(path) as f:
        return Config(yaml.safe_load(f))
