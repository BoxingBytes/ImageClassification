"""Training / evaluation engine (GPU-ready).

Plain PyTorch training loop with AdamW + cosine annealing, optional mixed
precision (AMP) on CUDA, and per-epoch test evaluation.  ``train_model``
returns the full per-epoch history, which the benchmark driver aggregates.
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn

from config import Config
from models import build_model


@dataclass
class EpochRecord:
    epoch: int
    train_loss: float
    train_acc: float
    test_loss: float
    test_acc: float
    elapsed: float


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_optimizer(model: nn.Module, cfg: Config):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = None
    if cfg.epochs:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    return opt, scheduler


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    """One pass over ``loader``. Training when ``optimizer`` is provided."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    use_amp = scaler is not None and scaler.is_enabled()
    autocast_dtype = torch.float16
    total_loss, total_correct, total_count = 0.0, 0, 0
    t0 = time.perf_counter()

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.set_grad_enabled(is_train):
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

        total_loss += float(loss.item()) * x.size(0)
        total_correct += int((logits.argmax(dim=1) == y).sum().item())
        total_count += x.size(0)

    return total_loss / total_count, total_correct / total_count, time.perf_counter() - t0


def train_model(
    cfg: Config,
    variant: str,
    train_loader,
    test_loader,
    run_tag: str = "",
    verbose: bool = True,
) -> List[EpochRecord]:
    """Train one model and return its per-epoch history."""
    device = torch.device(cfg.resolved_device)
    model = build_model(cfg, variant).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer, scheduler = get_optimizer(model, cfg)

    amp_enabled = cfg.use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)

    n_params = sum(p.numel() for p in model.parameters())
    if verbose:
        print(f"\n=== {variant}{run_tag} | {cfg.dataset} | {cfg.num_layers} layers "
              f"| {n_params/1e6:.2f}M params | device={device} | amp={amp_enabled} ===")

    history: List[EpochRecord] = []
    best_acc, best_state = 0.0, None

    for epoch in range(1, cfg.epochs + 1):
        tr_loss, tr_acc, tr_time = run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer, scaler=scaler
        )
        te_loss, te_acc, _ = run_epoch(model, test_loader, criterion, device)
        if scheduler is not None:
            scheduler.step()

        history.append(EpochRecord(epoch, tr_loss, tr_acc, te_loss, te_acc, tr_time))
        if te_acc > best_acc:
            best_acc = te_acc
            if cfg.save_checkpoints:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if verbose:
            print(f"epoch {epoch:03d}/{cfg.epochs} | "
                  f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
                  f"test_loss={te_loss:.4f} test_acc={te_acc:.4f} | "
                  f"{tr_time:.1f}s | lr={optimizer.param_groups[0]['lr']:.2e}")

    if cfg.save_checkpoints and best_state is not None:
        os.makedirs(cfg.save_dir, exist_ok=True)
        path = os.path.join(cfg.save_dir, f"{variant}{run_tag}_{cfg.dataset}_best.pt")
        torch.save({"model_state_dict": best_state, "best_acc": best_acc, "config": cfg.__dict__}, path)
        if verbose:
            print(f"saved best checkpoint ({best_acc:.4f}) -> {path}")

    if verbose:
        print(f"--- best test acc: {best_acc:.4f} ---")
    return history
