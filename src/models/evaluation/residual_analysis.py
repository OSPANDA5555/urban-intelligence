"""Residual distribution and sensor-level error analysis."""

from __future__ import annotations

from typing import Any

import numpy as np


def summarize_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute residual distribution summary statistics (y_pred - y_true)."""
    err = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
    return {
        "mean": round(float(np.mean(err)), 4),
        "std": round(float(np.std(err)), 4),
        "median": round(float(np.median(err)), 4),
        "p05": round(float(np.percentile(err, 5)), 4),
        "p25": round(float(np.percentile(err, 25)), 4),
        "p75": round(float(np.percentile(err, 75)), 4),
        "p95": round(float(np.percentile(err, 95)), 4),
    }


def analyze_sensor_errors(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensor_indices: np.ndarray,
    sensor_ids: list[str],
    sensor_missing_rates: dict[str, float] | None = None,
    min_observed_samples: int = 500,
    top_k: int = 10,
) -> dict[str, Any]:
    """Evaluate MAE/RMSE per sensor and flag sensors with insufficient samples."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    s_idx = np.asarray(sensor_indices, dtype=np.int32)
    abs_err = np.abs(yp - yt)
    sq_err = (yp - yt) ** 2

    records: list[dict[str, Any]] = []
    insufficient: list[dict[str, Any]] = []

    for idx, sid in enumerate(sensor_ids):
        mask = s_idx == idx
        count = int(mask.sum())
        miss_rate = (
            round(float(sensor_missing_rates.get(sid, 0.0)), 4)
            if sensor_missing_rates is not None
            else None
        )
        if count < min_observed_samples:
            insufficient.append({"sensor_id": sid, "n_samples": count, "missing_rate": miss_rate})
            continue
        records.append(
            {
                "sensor_id": sid,
                "n_samples": count,
                "mae": round(float(np.mean(abs_err[mask])), 4),
                "rmse": round(float(np.sqrt(np.mean(sq_err[mask]))), 4),
                "missing_rate": miss_rate,
            }
        )

    records_sorted = sorted(records, key=lambda r: r["mae"])
    return {
        "n_sensors_evaluated": len(records_sorted),
        "n_sensors_insufficient": len(insufficient),
        "min_observed_samples": int(min_observed_samples),
        "best_sensors": records_sorted[:top_k],
        "worst_sensors": list(reversed(records_sorted[-top_k:])),
        "insufficient_sensors": insufficient,
    }
