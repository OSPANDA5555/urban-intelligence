"""Masked PyTorch losses and original-unit multi-horizon metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.models.evaluation.metrics import compute_masked_metrics
from src.preprocessing.normalization import TrafficScaler


def masked_mse_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Mean squared error computed strictly over observed targets (`mask == 1`)."""
    mask_f = mask.to(preds.dtype)
    sq_err = (preds - targets) ** 2 * mask_f
    denom = mask_f.sum().clamp(min=1.0)
    return sq_err.sum() / denom


def masked_huber_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    delta: float = 1.0,
) -> torch.Tensor:
    """Huber loss computed strictly over observed targets (`mask == 1`)."""
    mask_f = mask.to(preds.dtype)
    per_elem = F.huber_loss(preds, targets, reduction="none", delta=float(delta))
    denom = mask_f.sum().clamp(min=1.0)
    return (per_elem * mask_f).sum() / denom


def evaluate_multi_horizon_metrics(
    preds_scaled: np.ndarray,
    targets_scaled: np.ndarray,
    masks: np.ndarray,
    scaler: TrafficScaler,
    horizon_map: dict[int, int],
    min_speed_for_mape: float = 5.0,
) -> dict[str, dict[str, Any]]:
    """Compute masked MAE/RMSE/R2/MAPE in original speed units per horizon.

    Args:
        preds_scaled:   (n_samples, horizon_steps, n_sensors)
        targets_scaled: (n_samples, horizon_steps, n_sensors)
        masks:          (n_samples, horizon_steps, n_sensors)
        horizon_map:    {horizon_minutes: 1-based step}, e.g. {15: 3, 30: 6, 60: 12}
    """
    preds_orig = scaler.inverse_transform(preds_scaled)
    targets_orig = scaler.inverse_transform(targets_scaled)
    out: dict[str, dict[str, Any]] = {}
    for h_min, h_step in sorted(horizon_map.items()):
        idx = int(h_step) - 1
        m = compute_masked_metrics(
            y_true_original=targets_orig[:, idx, :],
            y_pred_original=preds_orig[:, idx, :],
            observed_mask=masks[:, idx, :] > 0.5,
            min_speed_for_mape=min_speed_for_mape,
        )
        out[str(h_min)] = m
    return out
