"""FastAPI inference service.

Endpoints:
    GET  /health   -> {"status": "ok", "model_version": ...}
    POST /predict  -> multipart upload of a single image; returns Prediction

Run locally:
    uvicorn src.api.app:app --reload --port 8000
"""

from __future__ import annotations

import logging
import os

from fastapi import FastAPI, File, HTTPException, UploadFile

from src.inference.predict import Predictor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ballpen-api")

app = FastAPI(title="Ball-Pen Defect Detection", version="0.1.0")
_predictor: Predictor | None = None


def get_predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        uri = os.environ.get("MODEL_URI", "artifacts/model.pt")
        logger.info("loading model from %s", uri)
        _predictor = Predictor(model_uri=uri)
    return _predictor


@app.get("/health")
def health() -> dict:
    try:
        version = get_predictor().version
        return {"status": "ok", "model_version": version}
    except Exception as e:  # noqa: BLE001
        return {"status": "degraded", "error": str(e)}


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    if file.content_type not in {"image/png", "image/jpeg"}:
        raise HTTPException(status_code=415, detail=f"unsupported media type: {file.content_type}")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty file")
    try:
        result = get_predictor().predict(data)
    except Exception as e:  # noqa: BLE001
        logger.exception("inference failed")
        raise HTTPException(status_code=500, detail=str(e))
    return result.to_dict()
