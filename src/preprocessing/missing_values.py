"""Causal missing-value handling, masking, and auditing."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def convert_missing_codes_to_nan(
    df: pd.DataFrame,
    missing_codes: list[float] | tuple[float, ...] = (0.0,),
) -> tuple[pd.DataFrame, np.ndarray]:
    """Replace encoded missing values (e.g. 0.0) with NaN and return observed mask.

    Returns:
        cleaned_df: Float DataFrame with missing codes converted to NaN.
        observed_mask: Boolean ndarray of shape (time, sensors) where True means
            the raw reading was actually observed (neither NaN nor a missing code).
    """
    cleaned = df.astype(np.float64).copy()
    values = cleaned.to_numpy(copy=True)

    is_missing = np.isnan(values)
    for code in missing_codes:
        is_missing |= values == float(code)

    values[is_missing] = np.nan
    cleaned.iloc[:, :] = values
    observed_mask = ~is_missing

    logger.info(
        "Converted missing codes %s to NaN: %d/%d missing (%.4f%%)",
        list(missing_codes),
        int(is_missing.sum()),
        int(is_missing.size),
        100.0 * float(is_missing.mean()) if is_missing.size else 0.0,
    )
    return cleaned, observed_mask


def impute_causal(
    df_with_nan: pd.DataFrame,
    max_ffill_gap: int = 6,
    allow_train_only_interpolation: bool = False,
    train_end_idx: int | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Impute missing values causally without dropping or reordering sensors.

    By default, applies forward-fill limited to `max_ffill_gap` consecutive steps.
    Values after longer gaps remain NaN.

    If `allow_train_only_interpolation` is True and `train_end_idx` is given,
    linear interpolation (still limited to `max_ffill_gap`) is applied ONLY
    within rows `[:train_end_idx]`. Validation/test rows strictly use causal
    forward-fill.

    Returns:
        imputed_df: DataFrame after causal imputation (sensors unchanged).
        imputed_mask: Boolean ndarray of shape (time, sensors), True where a
            previously missing entry was filled.
    """
    if max_ffill_gap < 0:
        raise ValueError(f"max_ffill_gap must be >= 0, got {max_ffill_gap}")

    original_missing = df_with_nan.isna().to_numpy(copy=True)
    result = df_with_nan.copy()

    if max_ffill_gap > 0:
        if allow_train_only_interpolation and train_end_idx is not None:
            train_slice = result.iloc[:train_end_idx].interpolate(
                method="linear",
                axis=0,
                limit=max_ffill_gap,
                limit_direction="forward",
                limit_area="inside",
            )
            # Follow with forward-fill for trailing edge inside train, then causal ffill on full.
            result.iloc[:train_end_idx] = train_slice.ffill(limit=max_ffill_gap)
            if train_end_idx < len(result):
                # Causal forward-fill on val/test using only past values.
                result.iloc[train_end_idx:] = result.ffill(limit=max_ffill_gap).iloc[
                    train_end_idx:
                ]
        else:
            result = result.ffill(limit=max_ffill_gap)

    still_missing = result.isna().to_numpy(copy=False)
    imputed_mask = original_missing & (~still_missing)

    logger.info(
        "Causal imputation complete (max_ffill_gap=%d, train_interp=%s): "
        "filled %d/%d missing (remaining NaN=%d)",
        max_ffill_gap,
        allow_train_only_interpolation,
        int(imputed_mask.sum()),
        int(original_missing.sum()),
        int(still_missing.sum()),
    )
    return result, imputed_mask


def build_missing_audit(
    sensor_ids: list[str],
    observed_mask: np.ndarray,
    imputed_mask: np.ndarray,
    excessive_threshold: float = 0.15,
) -> dict[str, Any]:
    """Build overall and per-sensor missing/imputation audit statistics."""
    total = int(observed_mask.size)
    missing_before = int((~observed_mask).sum())
    imputed_count = int(imputed_mask.sum())
    missing_after = missing_before - imputed_count

    per_sensor_missing_frac = (~observed_mask).mean(axis=0)
    per_sensor_imputed_frac = imputed_mask.mean(axis=0)
    flagged_sensors = [
        {
            "sensor_id": sensor_ids[i],
            "missing_fraction": round(float(per_sensor_missing_frac[i]), 6),
        }
        for i in range(len(sensor_ids))
        if per_sensor_missing_frac[i] > excessive_threshold
    ]

    return {
        "total_values": total,
        "missing_before_count": missing_before,
        "missing_before_fraction": round(missing_before / total, 6) if total else 0.0,
        "imputed_count": imputed_count,
        "imputed_fraction_of_all": round(imputed_count / total, 6) if total else 0.0,
        "imputed_fraction_of_missing": (
            round(imputed_count / missing_before, 6) if missing_before else 0.0
        ),
        "remaining_nan_count": missing_after,
        "remaining_nan_fraction": round(missing_after / total, 6) if total else 0.0,
        "excessive_missing_threshold": float(excessive_threshold),
        "flagged_sensor_count": len(flagged_sensors),
        "flagged_sensors": flagged_sensors,
        "per_sensor_missing_min": round(float(per_sensor_missing_frac.min()), 6),
        "per_sensor_missing_median": round(float(np.median(per_sensor_missing_frac)), 6),
        "per_sensor_missing_max": round(float(per_sensor_missing_frac.max()), 6),
        "per_sensor_imputed_max": round(float(per_sensor_imputed_frac.max()), 6),
    }
