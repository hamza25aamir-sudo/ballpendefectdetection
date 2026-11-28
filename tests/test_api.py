"""Tests for the FastAPI inference service.

The fixture trains a one-epoch dummy model so we have a real checkpoint to
load. This is intentionally fast: 8 images per class, 64x64.
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from src.data.dataset import DEFAULT_CLASSES, build_dataloaders
from src.models.classifier import build_model


@pytest.fixture(scope="module")
def trained_checkpoint(tmp_path_factory, tiny_dataset) -> Path:
    train, _, _ = build_dataloaders(
        root=tiny_dataset, image_size=64, batch_size=4, num_workers=0
    )
    model = build_model("simple_cnn", num_classes=len(DEFAULT_CLASSES))
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    model.train()
    for x, y in train:
        optim.zero_grad()
        loss_fn(model(x), y).backward()
        optim.step()
        break  # one mini-batch is enough; we only need a valid checkpoint
    out = tmp_path_factory.mktemp("artifacts") / "model.pt"
    torch.save({"state_dict": model.state_dict(), "config": {"model": {"name": "simple_cnn", "num_classes": 5, "dropout": 0.2}}}, out)
    return out


@pytest.fixture(scope="module")
def client(trained_checkpoint, tiny_dataset):
    os.environ["MODEL_URI"] = str(trained_checkpoint)
    # import after env var is set so the predictor sees it
    from src.api import app as app_module
    app_module._predictor = None  # reset cache
    return TestClient(app_module.app), tiny_dataset


def test_health(client):
    c, _ = client
    r = c.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_known_label(client):
    c, root = client
    # send the first OK image
    img_path = next(iter((Path(root) / "ok").glob("*.png")))
    buf = io.BytesIO()
    Image.open(img_path).save(buf, format="PNG")
    buf.seek(0)
    r = c.post("/predict", files={"file": ("p.png", buf, "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in DEFAULT_CLASSES
    assert 0.0 <= body["confidence"] <= 1.0


def test_predict_rejects_text_upload(client):
    c, _ = client
    r = c.post("/predict", files={"file": ("p.txt", b"hello", "text/plain")})
    assert r.status_code == 415
