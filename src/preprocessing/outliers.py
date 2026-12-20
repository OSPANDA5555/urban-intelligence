"""Leakage-safe outlier detection and flagging (flag only by default)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def fit_outlier_thresholds(
    train_df: pd.DataFrame,
    iqr_multiplier: float = 1.5,
    min_plausible_speed: float = 0.0,
    max_plausible_speed: float = 120.0,
) -> dict[str, float]:
    """Compute IQR and domain outlier thresholds on OBSERVED training values only."""
    vals = train_df.to_numpy(dtype=np.float64, copy=False)
    observed = vals[~np.isnan(vals)]
    if observed.size == 0:
        raise ValueError("Cannot fit outlier thresholds: no observed training values.")

    q1 = float(np.percentile(observed, 25))
    q3 = float(np.percentile(observed, 75))
    iqr = q3 - q1

    thresholds = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "iqr_multiplier": float(iqr_multiplier),
        "iqr_lower": q1 - iqr_multiplier * iqr,
        "iqr_upper": q3 + iqr_multiplier * iqr,
        "domain_lower": float(min_plausible_speed),
        "domain_upper": float(max_plausible_speed),
        "train_observed_min": float(observed.min()),
        "train_observed_max": float(observed.max()),
    }
    logger.info(
        "Fitted outlier thresholds on %d observed train values: IQR=[%.2f, %.2f], domain=[%.2f, %.2f]",
        observed.size,
        thresholds["iqr_lower"],
        thresholds["iqr_upper"],
        thresholds["domain_lower"],
        thresholds["domain_upper"],
    )
    return thresholds


def detect_outliers(
    df_with_nan: pd.DataFrame,
    thresholds: dict[str, float],
    rolling_window_steps: int = 12,
    rolling_z_threshold: float = 4.0,
    rolling_min_periods: int = 6,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Flag suspicious readings without altering or deleting any values.

    Uses:
    1. Domain limits (invalid measurements outside plausible speed bounds).
    2. Global IQR bounds fitted on observed training values only.
    3. Strictly TRAILING rolling z-score (`center=False`) computed per sensor.

    Note:
        IQR and rolling-z flags are reported separately from domain flags so
        legitimate heavy congestion events can be distinguished from physically
        invalid readings.
    """
    vals = df_with_nan.to_numpy(dtype=np.float64, copy=False)
    observed = ~np.isnan(vals)

    # 1. Domain bounds (invalid readings).
    domain_mask = observed & (
        (vals < thresholds["domain_lower"]) | (vals > thresholds["domain_upper"])
    )

    # 2. IQR bounds (statistical tail — may include legitimate congestion).
    iqr_mask = observed & (
        (vals < thresholds["iqr_lower"]) | (vals > thresholds["iqr_upper"])
    )

    # 3. Trailing rolling z-score (strictly causal: uses observations <= t).
    rolling = df_with_nan.rolling(
        window=rolling_window_steps,
        min_periods=rolling_min_periods,
        center=False,
    )
    roll_mean = rolling.mean().to_numpy(dtype=np.float64, copy=False)
    roll_std = rolling.std().to_numpy(dtype=np.float64, copy=False)
    with np.errstate(divide="ignore", invalid="ignore"):
        roll_z = np.abs(vals - roll_mean) / np.where(roll_std > 1e-8, roll_std, np.nan)
    rolling_z_mask = observed & (roll_z > rolling_z_threshold)

    # Combined suspicious mask (any of the three criteria).
    combined_mask = domain_mask | iqr_mask | rolling_z_mask

    total_obs = int(observed.sum())
    summary: dict[str, Any] = {
        "total_observed_values": total_obs,
        "thresholds": thresholds,
        "rolling_window_steps": int(rolling_window_steps),
        "rolling_z_threshold": float(rolling_z_threshold),
        "rolling_min_periods": int(rolling_min_periods),
        "domain_invalid_count": int(domain_mask.sum()),
        "domain_invalid_fraction": (
            round(int(domain_mask.sum()) / total_obs, 6) if total_obs else 0.0
        ),
        "iqr_flagged_count": int(iqr_mask.sum()),
        "iqr_flagged_fraction": (
            round(int(iqr_mask.sum()) / total_obs, 6) if total_obs else 0.0
        ),
        "rolling_z_flagged_count": int(rolling_z_mask.sum()),
        "rolling_z_flagged_fraction": (
            round(int(rolling_z_mask.sum()) / total_obs, 6) if total_obs else 0.0
        ),
        "combined_flagged_count": int(combined_mask.sum()),
        "combined_flagged_fraction": (
            round(int(combined_mask.sum()) / total_obs, 6) if total_obs else 0.0
        ),
        "values_modified": False,
    }
    logger.info(
        "Outlier flagging complete (values_modified=False): domain=%d, iqr=%d, rolling_z=%d, combined=%d",
        summary["domain_invalid_count"],
        summary["iqr_flagged_count"],
        summary["rolling_z_flagged_count"],
        summary["combined_flagged_count"],
    )
    return combined_mask, summary
