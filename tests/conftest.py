"""Shared fixtures: a tiny synthetic dataset built once per test session."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

# add repo root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.generate_synthetic_data import CLASSES, make_image  # noqa: E402


@pytest.fixture(scope="session")
def tiny_dataset(tmp_path_factory) -> Path:
    """Creates 8 images per class (40 total) and returns the root path."""
    root = tmp_path_factory.mktemp("raw")
    rng = random.Random(0)
    for cls in CLASSES:
        d = root / cls
        d.mkdir(parents=True, exist_ok=True)
        for i in range(8):
            make_image(cls, rng).save(d / f"{i:02d}.png")
    return root
