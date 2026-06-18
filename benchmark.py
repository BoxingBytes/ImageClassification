"""Benchmark driver -- the ``vit_learning()`` equivalent.

Trains a set of algorithms (each over ``cfg.repeats`` seeds), aggregates the
per-epoch test accuracy into mean / min / max bands, and plots the result.

Default algorithm set mirrors the original experiment: kernel-ViT with 4, 3 and
2 transformer layers.  A standard ViT baseline is available too -- just include
it in the ``algorithms`` list.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import Config
from data import build_dataloaders
from engine import EpochRecord, set_seed, train_model


# An algorithm = (display name, variant, num_layers)
Algorithm = Tuple[str, str, int]

DEFAULT_ALGORITHMS: List[Algorithm] = [
    ("kvit4", "kvit", 4),
]

# Add the standard ViT baseline to this list to benchmark against it, e.g.:
# ALGORITHMS_WITH_BASELINE = [("vit", "vit", 4)] + DEFAULT_ALGORITHMS


@dataclass
class AggResult:
    epochs: np.ndarray
    mean: np.ndarray
    min: np.ndarray
    max: np.ndarray


def _aggregate(runs: List[List[EpochRecord]]) -> Optional[AggResult]:
    all_epochs = sorted({r.epoch for run in runs for r in run})
    if not all_epochs:
        return None
    matrix = []
    for run in runs:
        e2s = {r.epoch: r.test_acc for r in run}
        matrix.append([e2s.get(e, np.nan) for e in all_epochs])
    arr = np.array(matrix, dtype=float)
    return AggResult(
        epochs=np.array(all_epochs),
        mean=np.nanmean(arr, axis=0),
        min=np.nanmin(arr, axis=0),
        max=np.nanmax(arr, axis=0),
    )


def run_benchmark(
    cfg: Config,
    algorithms: Optional[List[Algorithm]] = None,
    plot: bool = True,
    save_plot: bool = True,
) -> Dict[str, AggResult]:
    """Run the full benchmark and return aggregated results per algorithm."""
    algorithms = algorithms or DEFAULT_ALGORITHMS

    # Build dataloaders once (independent of the algorithm / num_layers).
    train_loader, test_loader = build_dataloaders(cfg)

    base_seed = cfg.seed
    base_layers = cfg.num_layers
    aggregated: Dict[str, AggResult] = {}

    for name, variant, num_layers in algorithms:
        cfg.num_layers = num_layers
        runs: List[List[EpochRecord]] = []
        for r in range(cfg.repeats):
            cfg.seed = base_seed + r
            set_seed(cfg.seed)
            tag = f"_run{r}" if cfg.repeats > 1 else ""
            history = train_model(cfg, variant, train_loader, test_loader, run_tag=tag)
            runs.append(history)

        agg = _aggregate(runs)
        if agg is None:
            print(f"WARNING: no results for {name}; skipping")
            continue
        aggregated[name] = agg
        print(f"[{name}] final test acc: mean={agg.mean[-1]:.4f} "
              f"(min={agg.min[-1]:.4f}, max={agg.max[-1]:.4f})")

    cfg.seed = base_seed
    cfg.num_layers = base_layers

    if plot:
        _plot(cfg, aggregated, save_plot)
    return aggregated


def _plot(cfg: Config, aggregated: Dict[str, AggResult], save_plot: bool):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 5))
    colors = plt.cm.tab10.colors
    for i, (name, agg) in enumerate(aggregated.items()):
        c = colors[i % len(colors)]
        plt.plot(agg.epochs, agg.mean, label=name, color=c)
        if cfg.repeats > 1:
            plt.fill_between(agg.epochs, agg.min, agg.max, alpha=0.2, color=c)

    plt.xlabel("epoch")
    plt.ylabel("test accuracy")
    plt.title(f"ViT Learning -- {cfg.dataset} (train={cfg.train_subset}, bs={cfg.batch_size})")
    plt.legend()
    plt.grid(True)

    if save_plot:
        out_dir = os.path.join(os.path.dirname(os.path.realpath(__file__)), "experiments")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"VIT_Learning_{cfg.dataset}_{cfg.train_subset}_{cfg.batch_size}.png")
        plt.savefig(path, bbox_inches="tight")
        print(f"saved plot -> {path}")
    try:
        plt.show()
    except Exception:
        pass
