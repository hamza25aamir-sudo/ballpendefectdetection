"""Training loop with MLflow tracking and Model Registry promotion.

Run:
    python -m src.training.train --config configs/default.yaml

TODO(student):
    1. Log per-epoch train/val loss and val accuracy with mlflow.log_metric.
    2. Log the confusion matrix as a PNG artifact.
    3. Use mlflow.pytorch.log_model(...) and register the model.
    4. Programmatically transition the new version to "Staging".
    5. Persist a reference profile (mean/std per channel) for the drift module.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn

from src.config import load_config
from src.data.dataset import build_dataloaders
from src.models.classifier import build_model


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _device(pref: str) -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def _evaluate(model: nn.Module, loader, device: torch.device) -> tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    losses, preds, targets = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            losses.append(loss_fn(logits, y).item())
            preds.append(logits.argmax(1).cpu().numpy())
            targets.append(y.cpu().numpy())
    p = np.concatenate(preds)
    t = np.concatenate(targets)
    acc = (p == t).mean().item()
    return float(np.mean(losses)), acc, p, t


def _compute_reference_profile(loader, device: torch.device) -> dict:
    """Per-channel mean/std + small pixel sample, used by the drift module."""
    means, stds, samples = [], [], []
    for x, _ in loader:
        x = x.to(device)
        means.append(x.mean(dim=(0, 2, 3)).cpu().numpy())
        stds.append(x.std(dim=(0, 2, 3)).cpu().numpy())
        samples.append(x.flatten().cpu().numpy()[:1024])
    return {
        "channel_mean": np.mean(means, axis=0).tolist(),
        "channel_std": np.mean(stds, axis=0).tolist(),
        "pixel_sample": np.concatenate(samples)[:50_000].tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)

    _seed_everything(cfg["training"]["seed"])
    device = _device(cfg["training"]["device"])
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader = build_dataloaders(
        root=cfg["data"]["root"],
        classes=cfg["data"]["classes"],
        image_size=cfg["data"]["image_size"],
        batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
        train_frac=cfg["data"]["split"]["train"],
        val_frac=cfg["data"]["split"]["val"],
        seed=cfg["training"]["seed"],
    )

    model = build_model(
        cfg["model"]["name"],
        num_classes=cfg["model"]["num_classes"],
        dropout=cfg["model"]["dropout"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    loss_fn = nn.CrossEntropyLoss()

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["experiment_name"])

    with mlflow.start_run() as run:
        # log hyperparameters
        mlflow.log_params({
            "model": cfg["model"]["name"],
            "epochs": cfg["training"]["epochs"],
            "lr": cfg["training"]["lr"],
            "weight_decay": cfg["training"]["weight_decay"],
            "batch_size": cfg["data"]["batch_size"],
            "image_size": cfg["data"]["image_size"],
        })

        # ---- training loop ----
        for epoch in range(cfg["training"]["epochs"]):
            model.train()
            running = 0.0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                loss = loss_fn(model(x), y)
                loss.backward()
                optimizer.step()
                running += loss.item() * x.size(0)
            train_loss = running / len(train_loader.dataset)

            val_loss, val_acc, _, _ = _evaluate(model, val_loader, device)
            print(f"epoch {epoch+1:02d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")

            # TODO(student): mlflow.log_metric for train_loss, val_loss, val_acc
            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("val_loss", val_loss, step=epoch)
            mlflow.log_metric("val_acc", val_acc, step=epoch)

        # ---- final test evaluation ----
        test_loss, test_acc, preds, targets = _evaluate(model, test_loader, device)
        macro_f1 = f1_score(targets, preds, average="macro")
        print(f"TEST  loss={test_loss:.4f}  acc={test_acc:.4f}  macro_f1={macro_f1:.4f}")
        mlflow.log_metric("test_loss", test_loss)
        mlflow.log_metric("test_acc", test_acc)
        mlflow.log_metric("test_macro_f1", macro_f1)

        # confusion matrix as text artifact (TODO(student): also save as PNG)
        cm = confusion_matrix(targets, preds)
        cm_path = Path("artifacts/confusion_matrix.txt")
        cm_path.parent.mkdir(parents=True, exist_ok=True)
        cm_path.write_text(np.array2string(cm))
        mlflow.log_artifact(str(cm_path))

        # save raw weights (used by API when MODEL_URI points to a file)
        model_path = Path(cfg["artifacts"]["model_path"])
        model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "config": cfg.raw}, model_path)
        mlflow.log_artifact(str(model_path))

        # reference profile for drift detection
        ref = _compute_reference_profile(train_loader, device)
        ref_path = Path(cfg["artifacts"]["reference_profile"])
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        ref_path.write_text(json.dumps(ref))
        mlflow.log_artifact(str(ref_path))

        # TODO(student): register the model and promote to Staging
        # Hint:
        #   mlflow.pytorch.log_model(model, "model", registered_model_name=cfg["model_name"])
        #   client = mlflow.tracking.MlflowClient()
        #   v = client.get_latest_versions(cfg["model_name"], stages=["None"])[0].version
        #   client.transition_model_version_stage(cfg["model_name"], v, cfg["mlflow"]["promote_to"])
        print(f"Run id: {run.info.run_id}")


if __name__ == "__main__":
    main()
