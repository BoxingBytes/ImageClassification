"""Configuration and dataset registry for the ViT / Kernel-ViT benchmark.

This is a self-contained, GPU-ready, ``codpy``-free reimplementation of the
``vit_learning()`` experiment from ``docs/ch6/vit_standardized.py``.

The benchmark compares a (mostly) standard Vision Transformer against a
"kernel" variant (``kvit``) whose transformer blocks carry an extra
kernel-attention FFN branch and whose classification head is a cosine-kernel
attention layer.  Everything here is plain PyTorch so it runs on a Colab GPU
with no compiled dependencies.

To benchmark another image-classification dataset, add an entry to
``DATASETS`` (or pass ``dataset="..."`` if it is already registered) and the
rest of the pipeline adapts automatically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple

import torchvision as tv
from torchvision import datasets

from tiny_imagenet import TinyImageNet


# =====================================================================
# Dataset registry
# =====================================================================
@dataclass
class DatasetSpec:
    """Everything the pipeline needs to know about an image dataset."""

    ctor: Callable          # torchvision dataset class, called as ctor(root, train=, download=, transform=)
    num_classes: int
    in_channels: int
    img_size: int
    mean: Tuple[float, ...]
    std: Tuple[float, ...]
    # Light train-time augmentation (applied before ToTensor/Normalize).
    augment: bool = True
    # Recommended ViT patch size for this resolution (keeps token count -- and
    # thus the O(n^2) attention cost -- in a comparable regime across datasets).
    patch_size: int = 4


DATASETS = {
    "cifar10": DatasetSpec(
        ctor=datasets.CIFAR10,
        num_classes=10,
        in_channels=3,
        img_size=32,
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616),
    ),
    "cifar100": DatasetSpec(
        ctor=datasets.CIFAR100,
        num_classes=100,
        in_channels=3,
        img_size=32,
        mean=(0.5071, 0.4865, 0.4409),
        std=(0.2673, 0.2564, 0.2762),
    ),
    "mnist": DatasetSpec(
        ctor=datasets.MNIST,
        num_classes=10,
        in_channels=1,
        img_size=28,
        mean=(0.1307,),
        std=(0.3081,),
        augment=False,
    ),
    "fashionmnist": DatasetSpec(
        ctor=datasets.FashionMNIST,
        num_classes=10,
        in_channels=1,
        img_size=28,
        mean=(0.2860,),
        std=(0.3530,),
    ),
    "tiny-imagenet": DatasetSpec(
        ctor=TinyImageNet,       # downloaded/extracted on first use (see tiny_imagenet.py)
        num_classes=200,
        in_channels=3,
        img_size=64,
        mean=(0.4802, 0.4481, 0.3975),
        std=(0.2770, 0.2691, 0.2821),
        patch_size=8,            # 64/8 -> 64 patches, ~same attention cost as CIFAR patch-4
    ),
}


# =====================================================================
# Experiment configuration
# =====================================================================
@dataclass
class Config:
    # --- data ---
    dataset: str = "cifar10"
    data_root: str = "./data"
    train_subset: int = -1       # -1 for the full train split
    test_subset: int = -1            # -1 for the full test split
    batch_size: int = 100
    batch_test_size: int = 1000
    num_workers: int = 2

    # --- model (defaults match the original ch6 experiment) ---
    patch_size: int = 4
    embed_dim: int = 64
    num_heads: int = 4
    num_layers: int = 4
    dropout: float = 0.3

    # --- optimisation ---
    epochs: int = 50
    lr: float = 1e-3
    weight_decay: float = 5e-4
    label_smoothing: float = 0.05

    # --- runtime ---
    seed: int = 43
    repeats: int = 1                 # repeats per algorithm (different seeds), for mean/min/max bands
    device: str = "auto"             # "auto" | "cuda" | "cpu"
    use_amp: bool = True             # mixed precision (only active on cuda)
    save_dir: str = "./checkpoints_gcollab"
    save_checkpoints: bool = False   # save best checkpoint per run

    # --- filled in from the dataset registry (do not set by hand) ---
    num_classes: int = field(default=10, init=False)
    in_channels: int = field(default=3, init=False)
    img_size: int = field(default=32, init=False)
    mean: Tuple[float, ...] = field(default=(0.0,), init=False)
    std: Tuple[float, ...] = field(default=(1.0,), init=False)
    _augment: bool = field(default=True, init=False)

    def __post_init__(self):
        self.apply_dataset(self.dataset)

    def apply_dataset(self, name: str):
        """Pull dataset metadata (channels, size, normalisation) into the config."""
        if name not in DATASETS:
            raise KeyError(
                f"Unknown dataset '{name}'. Registered: {list(DATASETS)}. "
                f"Add a DatasetSpec to DATASETS in config.py to support a new one."
            )
        spec = DATASETS[name]
        self.dataset = name
        self.num_classes = spec.num_classes
        self.in_channels = spec.in_channels
        self.img_size = spec.img_size
        self.mean = spec.mean
        self.std = spec.std
        self._augment = spec.augment
        self.patch_size = spec.patch_size   # dataset-recommended default (CLI may override)
        return self

    # --- derived quantities ---
    @property
    def num_patches(self) -> int:
        return (self.img_size // self.patch_size) ** 2

    @property
    def num_tokens(self) -> int:
        return self.num_patches + 1  # +1 for the CLS token

    @property
    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"

    # --- transforms ---
    def train_transform(self):
        tfs = []
        if self._augment:
            tfs += [
                tv.transforms.RandomCrop(self.img_size, padding=4),
                tv.transforms.RandomHorizontalFlip(),
            ]
        tfs += [tv.transforms.ToTensor(), tv.transforms.Normalize(self.mean, self.std)]
        return tv.transforms.Compose(tfs)

    def test_transform(self):
        return tv.transforms.Compose(
            [tv.transforms.ToTensor(), tv.transforms.Normalize(self.mean, self.std)]
        )
