"""Dataset / dataloader construction.

Dataset-agnostic: works for any entry in ``config.DATASETS`` (CIFAR-10/100,
MNIST, FashionMNIST out of the box).  Standard torchvision datasets yield
``(image_tensor, class_index)`` pairs, which is exactly what the training loop
expects -- no one-hot encoding or index bookkeeping needed.
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from config import Config, DATASETS


def build_dataloaders(cfg: Config):
    """Return ``(train_loader, test_loader)`` for ``cfg.dataset``."""
    spec = DATASETS[cfg.dataset]

    train_set = spec.ctor(
        cfg.data_root, train=True, download=True, transform=cfg.train_transform()
    )
    test_set = spec.ctor(
        cfg.data_root, train=False, download=True, transform=cfg.test_transform()
    )

    if cfg.train_subset > 0 and cfg.train_subset < len(train_set):
        train_set, _ = torch.utils.data.random_split(
            train_set, [cfg.train_subset, len(train_set) - cfg.train_subset]
        )
    if cfg.test_subset > 0 and cfg.test_subset < len(test_set):
        test_set, _ = torch.utils.data.random_split(
            test_set, [cfg.test_subset, len(test_set) - cfg.test_subset]
        )

    pin = cfg.resolved_device == "cuda"
    train_loader = DataLoader(
        train_set,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        persistent_workers=cfg.num_workers > 0,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=cfg.batch_test_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        persistent_workers=cfg.num_workers > 0,
    )
    return train_loader, test_loader
