"""TinyImageNet-200 dataset adapter.

TinyImageNet is *not* shipped with torchvision, and its on-disk layout is not
directly compatible with ``ImageFolder``:

* ``train/<wnid>/images/*.JPEG``   -- an extra ``images/`` level (harmless:
  ``ImageFolder`` recurses, so the class is still ``<wnid>``).
* ``val/images/*.JPEG`` + ``val/val_annotations.txt`` -- all images are flat and
  the labels live in a text file, so ``ImageFolder`` cannot read it as-is.

This module downloads the archive (once), extracts it, and reorganises the
validation split into ``val/<wnid>/*.JPEG`` so that both splits are plain
``ImageFolder`` directories with an identical (alphabetical) class ordering.

The exposed class matches the torchvision-style signature the pipeline expects::

    TinyImageNet(root, train=True, download=True, transform=...)

so it can be dropped straight into ``config.DATASETS`` like any built-in dataset.
The official ``test`` split is unlabelled, so we use ``val`` as the test split.
"""

from __future__ import annotations

import os
import shutil
import urllib.request
import zipfile

from torchvision.datasets import ImageFolder

# Canonical Stanford CS231n mirror (~237 MB). If this ever goes down, the
# Hugging Face mirror "zh-plus/tiny-imagenet" carries the same data.
URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
ARCHIVE = "tiny-imagenet-200.zip"
DIRNAME = "tiny-imagenet-200"


def _download_and_extract(root: str) -> str:
    """Download + unzip the archive into ``root``; return the dataset dir."""
    os.makedirs(root, exist_ok=True)
    dest = os.path.join(root, DIRNAME)
    if os.path.isdir(dest):
        return dest

    archive = os.path.join(root, ARCHIVE)
    if not os.path.isfile(archive):
        print(f"Downloading TinyImageNet from {URL} ...")
        urllib.request.urlretrieve(URL, archive)
    print("Extracting TinyImageNet ...")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(root)
    return dest


def _reorganize_val(dest: str) -> None:
    """Convert ``val/images/*.JPEG`` + annotations into ``val/<wnid>/*.JPEG``.

    Idempotent: once reorganised (annotations file gone) it is a no-op.
    """
    val_dir = os.path.join(dest, "val")
    ann = os.path.join(val_dir, "val_annotations.txt")
    img_dir = os.path.join(val_dir, "images")
    if not os.path.isfile(ann):
        return  # already reorganised

    with open(ann) as f:
        mapping = {line.split("\t")[0]: line.split("\t")[1] for line in f}

    for fname, wnid in mapping.items():
        cls_dir = os.path.join(val_dir, wnid)
        os.makedirs(cls_dir, exist_ok=True)
        src = os.path.join(img_dir, fname)
        if os.path.isfile(src):
            shutil.move(src, os.path.join(cls_dir, fname))

    shutil.rmtree(img_dir, ignore_errors=True)
    os.remove(ann)


class TinyImageNet(ImageFolder):
    """TinyImageNet-200 as a torchvision-style ``ImageFolder``.

    Parameters mirror the built-in datasets so it slots into ``DATASETS``:
    ``train`` selects the train (100k) vs val (10k) split, ``download`` fetches
    and extracts the archive on first use.
    """

    def __init__(self, root, train=True, download=False, transform=None):
        dest = os.path.join(root, DIRNAME)
        if download:
            dest = _download_and_extract(root)
        if not os.path.isdir(dest):
            raise RuntimeError(
                f"TinyImageNet not found at {dest!r}. Pass download=True or "
                f"extract tiny-imagenet-200.zip into {root!r} manually."
            )
        _reorganize_val(dest)
        split_dir = os.path.join(dest, "train" if train else "val")
        super().__init__(split_dir, transform=transform)
