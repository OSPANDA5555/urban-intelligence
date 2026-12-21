"""Reusable PyTorch training, validation, prediction, and sanity-check engine."""

from __future__ import annotations

import logging
import math
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.evaluation.deep_learning_metrics import (
    masked_huber_loss,
    masked_mse_loss,
)
from src.models.training.early_stopping import EarlyStopping

logger = logging.getLogger(__name__)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _compute_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    loss_name: str,
    huber_delta: float,
) -> torch.Tensor:
    if loss_name == "mse":
        return masked_mse_loss(preds, targets, mask)
    if loss_name == "huber":
        return masked_huber_loss(preds, targets, mask, delta=huber_delta)
    raise ValueError(f"Unsupported loss '{loss_name}'. Use 'mse' or 'huber'.")


def overfit_tiny_batch_sanity_check(
    model: nn.Module,
    batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    steps: int = 80,
    lr: float = 0.01,
) -> dict[str, Any]:
    """Verify a model produces valid shapes and can overfit a single tiny batch."""
    model = model.to(device)
    model.train()
    x, y, m = (t.to(device) for t in batch)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    initial_loss = None
    final_loss = None
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        preds = model(x)
        if preds.shape != y.shape:
            raise AssertionError(
                f"Output shape {tuple(preds.shape)} != target shape {tuple(y.shape)}"
            )
        loss = masked_mse_loss(preds, y, m)
        loss_val = float(loss.item())
        if step == 0:
            initial_loss = loss_val
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        final_loss = loss_val

    return {
        "output_shape": list(preds.shape),
        "initial_loss": round(float(initial_loss), 6),
        "final_loss": round(float(final_loss), 6),
        "reduced_ratio": round(float(final_loss) / max(float(initial_loss), 1e-8), 6),
    }


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_name: str = "huber",
    huber_delta: float = 1.0,
) -> float:
    model.eval()
    total_loss = 0.0
    total_weight = 0.0
    with torch.no_grad():
        for x, y, m in loader:
            x, y, m = x.to(device), y.to(device), m.to(device)
            preds = model(x)
            loss = _compute_loss(preds, y, m, loss_name, huber_delta)
            w = float(m.sum().item())
            total_loss += float(loss.item()) * w
            total_weight += w
    return total_loss / max(total_weight, 1.0)


def predict_all(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run batched inference and return (preds, targets, masks, latency_ms)."""
    model.eval()
    preds_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    masks_list: list[np.ndarray] = []

    t0 = time.perf_counter()
    with torch.no_grad():
        for x, y, m in loader:
            x = x.to(device)
            preds = model(x).cpu().numpy().astype(np.float32)
            preds_list.append(preds)
            targets_list.append(y.numpy().astype(np.float32))
            masks_list.append(m.numpy().astype(np.float32))
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return (
        np.concatenate(preds_list, axis=0),
        np.concatenate(targets_list, axis=0),
        np.concatenate(masks_list, axis=0),
        float(latency_ms),
    )


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    lr: float = 0.001,
    max_epochs: int = 12,
    loss_name: str = "huber",
    huber_delta: float = 1.0,
    grad_clip_norm: float = 5.0,
    scheduler_patience: int = 2,
    scheduler_factor: float = 0.5,
    early_stopping_patience: int = 4,
    max_minutes: float = 8.0,
) -> dict[str, Any]:
    """Train a PyTorch model with validation-only early stopping and LR scheduling."""
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(scheduler_factor),
        patience=int(scheduler_patience),
    )
    stopper = EarlyStopping(patience=int(early_stopping_patience))

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "lr": []}
    t_start = time.perf_counter()
    status = "success"
    reason = ""

    for epoch in range(1, int(max_epochs) + 1):
        model.train()
        total_loss = 0.0
        total_weight = 0.0

        for x, y, m in train_loader:
            x, y, m = x.to(device), y.to(device), m.to(device)
            optimizer.zero_grad(set_to_none=True)
            preds = model(x)
            loss = _compute_loss(preds, y, m, loss_name, huber_delta)

            if not math.isfinite(float(loss.item())):
                status = "failed"
                reason = f"NaN/inf training loss at epoch {epoch}"
                logger.error(reason)
                return {
                    "status": status,
                    "reason": reason,
                    "history": history,
                    "epochs_run": epoch,
                    "best_epoch": stopper.best_epoch,
                    "best_val_loss": stopper.best_loss,
                    "train_seconds": round(time.perf_counter() - t_start, 2),
                }

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip_norm))
            optimizer.step()

            w = float(m.sum().item())
            total_loss += float(loss.item()) * w
            total_weight += w

        train_loss = total_loss / max(total_weight, 1.0)
        val_loss = evaluate_epoch(model, val_loader, device, loss_name, huber_delta)
        scheduler.step(val_loss)

        current_lr = float(optimizer.param_groups[0]["lr"])
        history["train_loss"].append(round(train_loss, 6))
        history["val_loss"].append(round(val_loss, 6))
        history["lr"].append(current_lr)

        stopper.step(val_loss, model, epoch)
        logger.info(
            "Epoch %02d/%02d | train=%.5f | val=%.5f | lr=%.2e | best=%.5f (ep %d)",
            epoch,
            max_epochs,
            train_loss,
            val_loss,
            current_lr,
            stopper.best_loss,
            stopper.best_epoch,
        )

        if stopper.should_stop:
            logger.info("Early stopping triggered at epoch %d.", epoch)
            break

        elapsed_min = (time.perf_counter() - t_start) / 60.0
        if elapsed_min >= max_minutes:
            reason = f"Reached max_minutes ({max_minutes}) at epoch {epoch}"
            logger.warning(reason)
            break

    stopper.restore_best(model)
    return {
        "status": status,
        "reason": reason,
        "history": history,
        "epochs_run": len(history["train_loss"]),
        "best_epoch": stopper.best_epoch,
        "best_val_loss": round(float(stopper.best_loss), 6),
        "train_seconds": round(time.perf_counter() - t_start, 2),
    }
