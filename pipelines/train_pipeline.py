"""Convenience wrapper that runs the full pipeline end-to-end.

Useful for the CI smoke test and the `make train` target.

Steps:
    1. Generate (or refresh) the synthetic dataset.
    2. Train and register a model.
    3. Spit out a tiny summary the report.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> None:
    print(">>", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    root = Path("data/raw")
    if not root.exists() or not any(root.iterdir()):
        run([sys.executable, "data/generate_synthetic_data.py", "--out", "data/raw", "--n-per-class", "200"])
    run([sys.executable, "-m", "src.training.train", "--config", "configs/default.yaml"])
    print("\nPipeline finished. See ./mlruns and ./artifacts for outputs.")


if __name__ == "__main__":
    main()
