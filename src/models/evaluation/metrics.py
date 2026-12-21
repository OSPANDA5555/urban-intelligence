"""Masked evaluation metrics in original traffic speed units."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.preprocessing.normalization import TrafficScaler


def inverse_scale_speeds(
    scaled_values: np.ndarray,
    scaler: TrafficScaler,
) -> np.ndarray:
    """Inverse-transform scaled speed predictions/values to original units."""
    return scaler.inverse_transform(np.asarray(scaled_values, dtype=np.float64))


def compute_masked_metrics(
    y_true_original: np.ndarray,
    y_pred_original: np.ndarray,
    observed_mask: np.ndarray | None = None,
    min_speed_for_mape: float = 5.0,
) -> dict[str, Any]:
    """Compute MAE, RMSE, R2, and thresholded MAPE on observed targets only.

    All inputs must already be in original speed units.
    """
    y_true = np.asarray(y_true_original, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred_original, dtype=np.float64).ravel()

    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}"
        )

    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if observed_mask is not None:
        mask_arr = np.asarray(observed_mask, dtype=bool).ravel()
        if mask_arr.shape != y_true.shape:
            raise ValueError(
                f"Mask shape {mask_arr.shape} does not match y_true {y_true.shape}"
            )
        valid &= mask_arr

    n_total = int(y_true.size)
    n_eval = int(valid.sum())
    n_excluded_missing = n_total - n_eval
    if n_eval == 0:
        raise ValueError("No valid observed target entries available for metric computation.")

    yt = y_true[valid]
    yp = y_pred[valid]
    err = yp - yt

    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    mape_valid = yt >= float(min_speed_for_mape)
    n_mape_eval = int(mape_valid.sum())
    n_mape_excluded = n_eval - n_mape_eval
    if n_mape_eval > 0:
        mape = float(np.mean(np.abs(err[mape_valid]) / yt[mape_valid]) * 100.0)
    else:
        mape = float("nan")

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "mape_pct": round(mape, 4) if np.isfinite(mape) else None,
        "mape_min_speed": float(min_speed_for_mape),
        "mape_excluded_count": n_mape_excluded,
        "mape_excluded_fraction": round(n_mape_excluded / n_eval, 6),
        "n_total": n_total,
        "n_evaluated": n_eval,
        "n_excluded_missing": n_excluded_missing,
    }


def compute_improvement_over_persistence(
    model_mae: float,
    persistence_mae: float,
    model_rmse: float,
    persistence_rmse: float,
) -> dict[str, float]:
    """Return absolute and relative % improvement over persistence (positive = better)."""
    mae_abs = persistence_mae - model_mae
    mae_pct = (mae_abs / persistence_mae * 100.0) if persistence_mae > 0 else 0.0
    rmse_abs = persistence_rmse - model_rmse
    rmse_pct = (rmse_abs / persistence_rmse * 100.0) if persistence_rmse > 0 else 0.0
    return {
        "mae_delta": round(float(mae_abs), 4),
        "mae_improvement_pct": round(float(mae_pct), 2),
        "rmse_delta": round(float(rmse_abs), 4),
        "rmse_improvement_pct": round(float(rmse_pct), 2),
    }
