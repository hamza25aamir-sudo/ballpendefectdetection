"""PyTorch dataset and dataloader builders for the ball-pen images.

The directory layout expected on disk is::

    data/raw/
        ok/0000.png ...
        missing_cap/0000.png ...
        ink_leak/...
        bent_body/...
        broken_tip/...
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Keep this list in sync with configs/default.yaml -> data.classes
DEFAULT_CLASSES = ("ok", "missing_cap", "ink_leak", "bent_body", "broken_tip")


def _list_samples(root: Path, classes: Sequence[str]) -> list[tuple[Path, int]]:
    samples: list[tuple[Path, int]] = []
    for idx, cls in enumerate(classes):
        cls_dir = root / cls
        if not cls_dir.exists():
            raise FileNotFoundError(f"missing class folder: {cls_dir}")
        for p in sorted(cls_dir.glob("*.png")):
            samples.append((p, idx))
    if not samples:
        raise RuntimeError(f"no images found under {root}")
    return samples


class BallPenDataset(Dataset):
    """Loads images of pens and returns (tensor, label) pairs."""

    def __init__(
        self,
        samples: list[tuple[Path, int]],
        image_size: int = 128,
        train: bool = False,
    ) -> None:
        self.samples = samples
        ops: list = [transforms.Grayscale(num_output_channels=1)]
        if train:
            ops += [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(degrees=8, translate=(0.05, 0.05)),
            ]
        ops += [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.25]),
        ]
        self.tfm = transforms.Compose(ops)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        # TODO(student): load `path` with PIL, apply self.tfm, and return (tensor, label).
        # Hint: PIL.Image.open(path).convert("L") gives grayscale.
        path, label = self.samples[idx]
        image = Image.open(path).convert("L")
        return self.tfm(image), label


def stratified_split(
    samples: list[tuple[Path, int]],
    train_frac: float,
    val_frac: float,
    seed: int = 42,
) -> tuple[list, list, list]:
    """Stratified split by class label."""
    rng = np.random.default_rng(seed)
    by_class: dict[int, list[tuple[Path, int]]] = {}
    for s in samples:
        by_class.setdefault(s[1], []).append(s)

    train, val, test = [], [], []
    for label, items in by_class.items():
        idx = rng.permutation(len(items))
        n_train = int(len(items) * train_frac)
        n_val = int(len(items) * val_frac)
        for i in idx[:n_train]:
            train.append(items[i])
        for i in idx[n_train : n_train + n_val]:
            val.append(items[i])
        for i in idx[n_train + n_val :]:
            test.append(items[i])
    return train, val, test


def build_dataloaders(
    root: str | Path,
    classes: Sequence[str] = DEFAULT_CLASSES,
    image_size: int = 128,
    batch_size: int = 32,
    num_workers: int = 2,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Returns (train_loader, val_loader, test_loader)."""
    samples = _list_samples(Path(root), classes)
    train_s, val_s, test_s = stratified_split(samples, train_frac, val_frac, seed=seed)

    train_ds = BallPenDataset(train_s, image_size=image_size, train=True)
    val_ds = BallPenDataset(val_s, image_size=image_size, train=False)
    test_ds = BallPenDataset(test_s, image_size=image_size, train=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader
