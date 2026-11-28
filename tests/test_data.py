"""Tests for dataset loading and stratified splitting."""

from __future__ import annotations

from collections import Counter

from src.data.dataset import DEFAULT_CLASSES, build_dataloaders


def test_dataloaders_shapes(tiny_dataset):
    train, val, test = build_dataloaders(
        root=tiny_dataset,
        classes=DEFAULT_CLASSES,
        image_size=64,
        batch_size=4,
        num_workers=0,
    )
    x, y = next(iter(train))
    assert x.shape[1:] == (1, 64, 64)
    assert y.dtype.is_floating_point is False


def test_split_is_stratified(tiny_dataset):
    train, val, test = build_dataloaders(
        root=tiny_dataset,
        classes=DEFAULT_CLASSES,
        image_size=64,
        batch_size=4,
        num_workers=0,
    )
    # every class must appear in every split
    for loader in (train, val, test):
        labels = [y for _, ys in loader for y in ys.tolist()]
        counts = Counter(labels)
        assert set(counts.keys()) == set(range(len(DEFAULT_CLASSES))), counts


# TODO(student): add a third test that checks the train/val/test ratio is ~70/15/15.
