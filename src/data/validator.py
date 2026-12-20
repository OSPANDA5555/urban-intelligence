"""Data validation utilities for wide traffic sensor DataFrames."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def measure_sampling_interval_minutes(index: pd.DatetimeIndex) -> float:
    """Measure the modal (most frequent) positive sampling interval in minutes."""
    if len(index) < 2:
        raise ValueError("Need at least two timestamps to measure sampling interval.")
    diffs = index.to_series().diff().dropna()
    positive_diffs = diffs[diffs > pd.Timedelta(0)]
    if positive_diffs.empty:
        raise ValueError("No positive timestamp differences found.")
    modal_delta = positive_diffs.mode().iloc[0]
    return float(modal_delta.total_seconds() / 60.0)


def validate_traffic_dataframe(
    df: pd.DataFrame,
    dataset_name: str,
    validation_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Validate structure, dtypes, timestamps, sensor IDs, and numeric bounds.

    Returns a JSON-serializable validation report dictionary.
    """
    issues: list[str] = []

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas.DataFrame, got {type(df).__name__}")
    if df.empty:
        issues.append("DataFrame is empty.")
    if not isinstance(df.index, pd.DatetimeIndex):
        issues.append(f"Index must be DatetimeIndex, got {type(df.index).__name__}.")

    # Sensor identifier checks.
    sensor_ids = [str(c) for c in df.columns]
    n_unique_sensors = len(set(sensor_ids))
    duplicate_sensor_ids = len(sensor_ids) - n_unique_sensors
    if duplicate_sensor_ids > 0:
        issues.append(f"Found {duplicate_sensor_ids} duplicate sensor IDs in columns.")
    empty_sensor_ids = sum(1 for s in sensor_ids if not s.strip())
    if empty_sensor_ids > 0:
        issues.append(f"Found {empty_sensor_ids} empty sensor IDs.")

    # Numeric dtype checks.
    non_numeric_cols = [
        str(col) for col, dtype in df.dtypes.items() if not pd.api.types.is_numeric_dtype(dtype)
    ]
    if non_numeric_cols:
        issues.append(f"Non-numeric columns detected: {non_numeric_cols[:5]}")

    # Timestamp checks.
    tz_info = str(df.index.tz) if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None else None
    is_monotonic = bool(df.index.is_monotonic_increasing)
    duplicate_timestamps = int(df.index.duplicated().sum())
    if not is_monotonic:
        issues.append("Timestamp index is not monotonically increasing.")
    if duplicate_timestamps > 0:
        issues.append(f"Found {duplicate_timestamps} duplicate timestamps.")

    expected_freq_min = float(validation_cfg.get("expected_freq_minutes", 5))
    measured_freq_min: float | None = None
    irregular_intervals = 0
    gap_count = 0
    gap_examples: list[dict[str, Any]] = []

    if isinstance(df.index, pd.DatetimeIndex) and len(df.index) >= 2:
        measured_freq_min = measure_sampling_interval_minutes(df.index)
        expected_delta = pd.Timedelta(minutes=expected_freq_min)
        diffs = df.index.to_series().diff().dropna()
        irregular_mask = diffs != expected_delta
        irregular_intervals = int(irregular_mask.sum())
        gap_mask = diffs > expected_delta
        gap_count = int(gap_mask.sum())
        if gap_count > 0:
            for ts in diffs[gap_mask].index[:5]:
                gap_examples.append(
                    {
                        "resume_timestamp": str(ts),
                        "gap_minutes": float(diffs.loc[ts].total_seconds() / 60.0),
                    }
                )
        if abs(measured_freq_min - expected_freq_min) > 1e-6:
            issues.append(
                f"Measured sampling interval ({measured_freq_min} min) differs from "
                f"expected ({expected_freq_min} min)."
            )

    # Numeric value checks.
    values = df.to_numpy(dtype=np.float64, copy=False)
    nan_count = int(np.isnan(values).sum())
    inf_count = int(np.isinf(values).sum())
    neg_count = int((values < 0).sum())
    zero_count = int((values == 0).sum())
    max_plausible = float(validation_cfg.get("max_plausible_speed", 120.0))
    above_max_count = int((values > max_plausible).sum())

    if inf_count > 0:
        issues.append(f"Found {inf_count} infinite values.")
    if not validation_cfg.get("allow_negative_values", False) and neg_count > 0:
        issues.append(f"Found {neg_count} negative speed values.")
    if above_max_count > 0:
        issues.append(f"Found {above_max_count} values above {max_plausible}.")

    report: dict[str, Any] = {
        "dataset": dataset_name,
        "valid": len(issues) == 0,
        "issues": issues,
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "sensor_count": int(df.shape[1]),
        "duplicate_sensor_ids": int(duplicate_sensor_ids),
        "non_numeric_columns": non_numeric_cols,
        "dtypes": {str(k): int(v) for k, v in df.dtypes.value_counts().items()},
        "timestamp_checks": {
            "timezone": tz_info,
            "is_timezone_naive": tz_info is None,
            "start": str(df.index.min()) if len(df) > 0 else None,
            "end": str(df.index.max()) if len(df) > 0 else None,
            "is_monotonic_increasing": is_monotonic,
            "duplicate_timestamps": duplicate_timestamps,
            "expected_interval_minutes": expected_freq_min,
            "measured_interval_minutes": measured_freq_min,
            "irregular_intervals": irregular_intervals,
            "gap_count": gap_count,
            "gap_examples": gap_examples,
        },
        "value_checks": {
            "total_values": int(values.size),
            "nan_count": nan_count,
            "inf_count": inf_count,
            "negative_count": neg_count,
            "zero_count": zero_count,
            "zero_fraction": round(zero_count / values.size, 6) if values.size else 0.0,
            "above_max_plausible_count": above_max_count,
            "max_plausible_speed": max_plausible,
        },
    }

    logger.info(
        "Validated %s: shape=%s, valid=%s, issues=%d",
        dataset_name,
        report["shape"],
        report["valid"],
        len(issues),
    )
    return report


def save_validation_report(report: dict[str, Any], output_path: Path) -> Path:
    """Save validation report as formatted JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return output_path
