"""Synthetic conveyor-camera image generator for the ball-pen line.

Produces 128x128 grayscale PNGs of stylized ball pens on a noisy belt
background. Five classes are emitted; defects are introduced procedurally so
that a small CNN can reach > 90% test accuracy without real-world data.

Usage:
    python data/generate_synthetic_data.py --out data/raw --n-per-class 400 --seed 42
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CLASSES = ["ok", "missing_cap", "ink_leak", "bent_body", "broken_tip"]
IMG_SIZE = 128


def _belt_background(rng: random.Random) -> Image.Image:
    """Noisy gray conveyor-belt background."""
    arr = np.full((IMG_SIZE, IMG_SIZE), 180, dtype=np.uint8)
    noise = np.array(
        [[rng.gauss(0, 8) for _ in range(IMG_SIZE)] for _ in range(IMG_SIZE)],
        dtype=np.float32,
    )
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    # belt seams
    for y in (32, 96):
        arr[y - 1 : y + 1, :] = 150
    return Image.fromarray(arr, mode="L")


def _draw_pen(
    img: Image.Image,
    *,
    angle_deg: float = 0.0,
    cap: bool = True,
    tip: bool = True,
    ink_leak: bool = False,
    bent: bool = False,
    rng: random.Random,
) -> None:
    """Draw a stylized horizontal pen on top of the belt."""
    layer = Image.new("L", (IMG_SIZE, IMG_SIZE), 0)
    draw = ImageDraw.Draw(layer)

    # body
    body_color = 60
    cx, cy = IMG_SIZE // 2, IMG_SIZE // 2
    half_len = 44
    half_h = 6

    if bent:
        # piecewise body to fake curvature
        for dx in range(-half_len, half_len, 4):
            offset = int(6 * math.sin((dx + half_len) / (2 * half_len) * math.pi))
            draw.rectangle(
                [cx + dx, cy - half_h + offset, cx + dx + 4, cy + half_h + offset],
                fill=body_color,
            )
    else:
        draw.rectangle([cx - half_len, cy - half_h, cx + half_len, cy + half_h], fill=body_color)

    # cap (left side)
    if cap:
        draw.rectangle([cx - half_len - 12, cy - half_h - 1, cx - half_len, cy + half_h + 1], fill=30)
        draw.rectangle([cx - half_len - 14, cy - 2, cx - half_len - 12, cy + 2], fill=30)  # clip

    # tip (right side)
    if tip:
        draw.polygon(
            [
                (cx + half_len, cy - half_h),
                (cx + half_len + 10, cy),
                (cx + half_len, cy + half_h),
            ],
            fill=40,
        )
    else:
        # broken / fractured tip stub
        draw.polygon(
            [
                (cx + half_len, cy - half_h),
                (cx + half_len + rng.randint(2, 5), cy + rng.randint(-2, 2)),
                (cx + half_len, cy + half_h),
            ],
            fill=40,
        )

    if ink_leak:
        # dark blob near the tip
        bx = cx + half_len + rng.randint(-4, 6)
        by = cy + rng.randint(-3, 3)
        for r in range(8, 0, -1):
            draw.ellipse([bx - r, by - r, bx + r, by + r], fill=max(0, 20 + (8 - r) * 4))

    # rotate slightly to simulate pose variation
    if angle_deg != 0.0:
        layer = layer.rotate(angle_deg, resample=Image.BILINEAR)

    # composite the pen onto the belt
    base = np.array(img, dtype=np.int16)
    pen = np.array(layer, dtype=np.int16)
    mask = pen > 0
    base[mask] = pen[mask]
    out = np.clip(base, 0, 255).astype(np.uint8)
    img.paste(Image.fromarray(out, mode="L"))


def make_image(label: str, rng: random.Random) -> Image.Image:
    img = _belt_background(rng)
    angle = rng.uniform(-8, 8)
    if label == "ok":
        _draw_pen(img, angle_deg=angle, rng=rng)
    elif label == "missing_cap":
        _draw_pen(img, angle_deg=angle, cap=False, rng=rng)
    elif label == "ink_leak":
        _draw_pen(img, angle_deg=angle, ink_leak=True, rng=rng)
    elif label == "bent_body":
        _draw_pen(img, angle_deg=angle, bent=True, rng=rng)
    elif label == "broken_tip":
        _draw_pen(img, angle_deg=angle, tip=False, rng=rng)
    else:
        raise ValueError(f"unknown class: {label}")
    return img


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("data/raw"))
    p.add_argument("--n-per-class", type=int, default=400)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    for cls in CLASSES:
        cls_dir = args.out / cls
        cls_dir.mkdir(exist_ok=True)
        for i in range(args.n_per_class):
            img = make_image(cls, rng)
            img.save(cls_dir / f"{i:04d}.png")
        print(f"  {cls}: {args.n_per_class} images -> {cls_dir}")

    print(f"Done. Total: {args.n_per_class * len(CLASSES)} images at {args.out}")


if __name__ == "__main__":
    main()
