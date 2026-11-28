"""Tests for the CNN classifier."""

from __future__ import annotations

import torch

from src.models.classifier import build_model


def test_forward_shape():
    model = build_model("simple_cnn", num_classes=5)
    x = torch.randn(2, 1, 128, 128)
    out = model(x)
    assert out.shape == (2, 5)


def test_param_budget():
    """Keep the model small — this exercise targets edge deployment."""
    model = build_model("simple_cnn", num_classes=5)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < 1_000_000, f"too many params: {n_params}"
