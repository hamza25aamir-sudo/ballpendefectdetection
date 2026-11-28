"""Data drift detection for the live conveyor stream.

Compares the pixel distribution of a batch of live images against a reference
profile that was persisted at training time. Uses the two-sample
Kolmogorov-Smirnov test.

CLI:
    python -m src.monitoring.drift \
        --live data/live_sample/ \
        --reference artifacts/reference_profile.json \
        --alpha 0.01
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import ks_2samp


def _load_pixel_sample(folder: Path, max_images: int = 200) -> np.ndarray:
    pixels: list[float] = []
    paths = sorted(folder.glob("*.png"))[:max_images]
    if not paths:
        raise FileNotFoundError(f"no images found in {folder}")
    for p in paths:
        arr = np.asarray(Image.open(p).convert("L"), dtype=np.float32) / 255.0
        # match the normalization used at training
        arr = (arr - 0.5) / 0.25
        pixels.extend(arr.flatten().tolist())
    return np.asarray(pixels, dtype=np.float32)


def detect_drift(
    live_pixels: np.ndarray,
    reference: dict,
    alpha: float = 0.01,
) -> dict:
    """Returns a report dict with KS statistic, p-value and a boolean flag.

    TODO(student): extend to per-channel comparison if the data becomes RGB.
    """
    ref_pixels = np.asarray(reference["pixel_sample"], dtype=np.float32)
    # downsample live to ref length to keep the test cheap
    n = min(len(live_pixels), len(ref_pixels))
    rng = np.random.default_rng(0)
    live_sample = rng.choice(live_pixels, size=n, replace=False)
    ref_sample = rng.choice(ref_pixels, size=n, replace=False)

    stat, p_value = ks_2samp(live_sample, ref_sample)
    drift = bool(p_value < alpha)
    return {
        "ks_statistic": float(stat),
        "p_value": float(p_value),
        "alpha": alpha,
        "drift_detected": drift,
        "n_pixels_compared": int(n),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--live", type=Path, required=True, help="folder with live PNGs")
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--alpha", type=float, default=0.01)
    args = p.parse_args()

    reference = json.loads(args.reference.read_text())
    live = _load_pixel_sample(args.live)
    report = detect_drift(live, reference, alpha=args.alpha)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
