"""Advanced slice-based error analysis on validation predictions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_train_free_flow_speeds(
    targets_raw_train: np.ndarray,
    observed_mask_train: np.ndarray,
    quantile: float = 0.95,
) -> np.ndarray:
    """Per-sensor free-flow speed proxy from OBSERVED training speeds."""
    masked = np.where(observed_mask_train, targets_raw_train, np.nan).astype(np.float64)
    with np.errstate(all="ignore"):
        ff = np.nanquantile(masked, quantile, axis=0)
    fallback = float(np.nanquantile(masked, quantile))
    return np.where(np.isfinite(ff) & (ff > 1.0), ff, fallback).astype(np.float32)


def assign_congestion_bins(
    speeds: np.ndarray,
    free_flow_per_row: np.ndarray,
    thresholds: dict[str, float],
) -> np.ndarray:
    """Assign dataset-relative congestion categories (not an official traffic standard)."""
    ratio = np.asarray(speeds, dtype=np.float64) / np.maximum(
        np.asarray(free_flow_per_row, dtype=np.float64), 1.0
    )
    out = np.full(ratio.shape, "low", dtype="<U10")
    out[ratio < float(thresholds["moderate_max_ratio"])] = "moderate"
    out[ratio < float(thresholds["high_max_ratio"])] = "high"
    out[ratio < float(thresholds["severe_max_ratio"])] = "severe"
    return out


def compute_slice_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: np.ndarray,
    min_samples: int = 500,
) -> dict[str, Any]:
    """Compute MAE/RMSE per slice label, skipping slices below `min_samples`."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    lbl = np.asarray(labels)
    abs_err = np.abs(yp - yt)
    sq_err = (yp - yt) ** 2

    out: dict[str, Any] = {}
    for val in sorted(np.unique(lbl).tolist()):
        mask = lbl == val
        n = int(mask.sum())
        if n < int(min_samples):
            out[str(val)] = {"n_samples": n, "status": "insufficient_samples"}
            continue
        out[str(val)] = {
            "n_samples": n,
            "mae": round(float(np.mean(abs_err[mask])), 4),
            "rmse": round(float(np.sqrt(np.mean(sq_err[mask]))), 4),
            "bias": round(float(np.mean(yp[mask] - yt[mask])), 4),
        }
    return out


def run_advanced_error_analysis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    last_observed_speed: np.ndarray,
    sensor_indices: np.ndarray,
    timestamps_str: np.ndarray,
    free_flow_speeds: np.ndarray,
    time_buckets: dict[str, list[int]],
    congestion_thresholds: dict[str, float],
    min_samples_per_slice: int = 500,
) -> dict[str, Any]:
    """Analyze errors by time-of-day, weekday/weekend, and dataset-relative congestion."""
    dt = pd.to_datetime(timestamps_str)
    hours = dt.hour.to_numpy(dtype=np.int32)
    is_weekend = np.where(dt.day_of_week.to_numpy() >= 5, "weekend", "weekday")

    tod_label = np.full(len(hours), "other", dtype="<U16")
    for bucket, (start_h, end_h) in time_buckets.items():
        tod_label[(hours >= int(start_h)) & (hours < int(end_h))] = bucket

    ff_row = free_flow_speeds[np.asarray(sensor_indices, dtype=np.int32)]
    cong_input = assign_congestion_bins(last_observed_speed, ff_row, congestion_thresholds)
    cong_target = assign_congestion_bins(y_true, ff_row, congestion_thresholds)

    return {
        "timezone_note": "Timestamps are timezone-naive and assumed local time (unverified).",
        "congestion_label_note": "Dataset-relative (fraction of per-sensor train 95th-pct speed), not an official traffic standard.",
        "by_time_of_day": compute_slice_metrics(y_true, y_pred, tod_label, min_samples_per_slice),
        "by_day_type": compute_slice_metrics(y_true, y_pred, is_weekend, min_samples_per_slice),
        "by_congestion_last_input": compute_slice_metrics(y_true, y_pred, cong_input, min_samples_per_slice),
        "by_congestion_realized_target_diagnostic": compute_slice_metrics(y_true, y_pred, cong_target, min_samples_per_slice),
    }
