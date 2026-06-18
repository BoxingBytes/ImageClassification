"""Command-line entry point for the ViT / Kernel-ViT benchmark.

Examples
--------
Full CIFAR-10 benchmark (the original experiment), on GPU if available::

    python run.py

Quick smoke test (tiny subset, few epochs)::

    python run.py --train-subset 2000 --epochs 3 --dataset cifar10

Another dataset, including the standard ViT baseline::

    python run.py --dataset cifar100 --with-baseline
"""

from __future__ import annotations

import argparse

from benchmark import DEFAULT_ALGORITHMS, run_benchmark
from config import DATASETS, Config


def parse_args():
    p = argparse.ArgumentParser(description="ViT vs Kernel-ViT benchmark (GPU-ready)")
    p.add_argument("--dataset", default="cifar10", choices=list(DATASETS))
    p.add_argument("--data-root", default="./data")
    p.add_argument("--train-subset", type=int, default=50_000, help="-1 for full split")
    p.add_argument("--test-subset", type=int, default=-1, help="-1 for full split")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--embed-dim", type=int, default=64)
    p.add_argument("--patch-size", type=int, default=None,
                   help="override the dataset's recommended patch size")
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    p.add_argument("--no-baseline", action="store_true", default=False,
                   help="Don't train vit baseline (default: train it)")
    p.add_argument("--save-checkpoints", action="store_true")
    return p.parse_args()


def config_from_args(args) -> Config:
    cfg = Config(dataset=args.dataset)
    cfg.data_root = args.data_root
    cfg.train_subset = args.train_subset
    cfg.test_subset = args.test_subset
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.repeats = args.repeats
    cfg.embed_dim = args.embed_dim
    if args.patch_size is not None:          # keep the dataset-recommended default otherwise
        cfg.patch_size = args.patch_size
    cfg.num_heads = args.num_heads
    cfg.lr = args.lr
    cfg.seed = args.seed
    cfg.num_workers = args.num_workers
    cfg.device = args.device
    cfg.use_amp = not args.no_amp
    cfg.save_checkpoints = args.save_checkpoints
    return cfg


def main():
    args = parse_args()
    cfg = config_from_args(args)

    algorithms = list(DEFAULT_ALGORITHMS)
    if not args.no_baseline:
        algorithms =  algorithms + [("vit", "vit", cfg.num_layers)]

    print(f"Running benchmark: {[a[0] for a in algorithms]}")
    run_benchmark(cfg, algorithms=algorithms)


if __name__ == "__main__":
    main()
