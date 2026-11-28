"""Simple CNN classifier for 5-class pen defect detection.

Input: (B, 1, 128, 128) grayscale tensors, normalized to mean=0.5/std=0.25.
Output: (B, num_classes) logits.

TODO(student):
    Replace the placeholder backbone with a real CNN (Conv -> BN -> ReLU -> Pool blocks).
    Aim for < 1M parameters and > 90% test accuracy.
"""

from __future__ import annotations

import torch
from torch import nn


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int = 5, dropout: float = 0.2) -> None:
        super().__init__()

        def block(in_c: int, out_c: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            block(1, 16),    # 128 -> 64
            block(16, 32),   # 64 -> 32
            block(32, 64),   # 32 -> 16
            block(64, 64),   # 16 -> 8
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def build_model(name: str, **kwargs) -> nn.Module:
    if name == "simple_cnn":
        return SimpleCNN(**kwargs)
    raise ValueError(f"unknown model: {name}")
