"""Prediction wrapper used by the API.

Loads a model either from a local checkpoint (path ending in .pt) or from
the MLflow Model Registry (URIs like ``models:/ballpen-defect/Production``).
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from src.models.classifier import build_model

DEFAULT_CLASSES = ("ok", "missing_cap", "ink_leak", "bent_body", "broken_tip")


@dataclass
class Prediction:
    label: str
    confidence: float
    model_version: str

    def to_dict(self) -> dict:
        return {"label": self.label, "confidence": self.confidence, "model_version": self.model_version}


class Predictor:
    def __init__(self, model_uri: str | None = None, image_size: int = 128) -> None:
        self.model_uri = model_uri or os.environ.get("MODEL_URI", "artifacts/model.pt")
        self.image_size = image_size
        self.classes = DEFAULT_CLASSES
        self._tfm = transforms.Compose(
            [
                transforms.Grayscale(num_output_channels=1),
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.25]),
            ]
        )
        self.model, self.version = self._load(self.model_uri)
        self.model.eval()

    def _load(self, uri: str) -> tuple[torch.nn.Module, str]:
        if uri.startswith("models:/") or uri.startswith("runs:/"):
            # MLflow registry path
            import mlflow.pytorch  # imported lazily to keep tests light

            model = mlflow.pytorch.load_model(uri)
            return model, uri
        # local checkpoint
        ckpt = torch.load(Path(uri), map_location="cpu")
        cfg = ckpt.get("config", {})
        model = build_model(
            cfg.get("model", {}).get("name", "simple_cnn"),
            num_classes=cfg.get("model", {}).get("num_classes", 5),
            dropout=cfg.get("model", {}).get("dropout", 0.2),
        )
        model.load_state_dict(ckpt["state_dict"])
        return model, Path(uri).name

    def predict(self, image_bytes: bytes) -> Prediction:
        # TODO(student): decode the bytes with PIL, apply self._tfm, run the model
        # under torch.no_grad(), softmax over logits, and return a Prediction.
        img = Image.open(io.BytesIO(image_bytes))
        x = self._tfm(img).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)[0]
            idx = int(torch.argmax(probs).item())
        return Prediction(
            label=self.classes[idx],
            confidence=float(probs[idx].item()),
            model_version=self.version,
        )
