"""Strictly causal historical lag and trailing rolling features (tabular view)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.preprocessing_config import minutes_to_steps


def build_tabular_historical_features(
    speed_df: pd.DataFrame,
    temporal_df: pd.DataFrame,
    lag_steps: list[int] | tuple[int, ...] = (1, 2, 3),
    rolling_window_minutes: list[float] | tuple[float, ...] = (15, 60),
    sampling_interval_minutes: float = 5.0,
    sensor_id: str | None = None,
) -> pd.DataFrame:
    """Build causal tabular features for a single sensor (for Phase 3 baselines).

    Leakage guarantee:
        Every feature at timestamp `t` uses observations up to and including `t`,
        and strictly nothing after `t`.
        - Lag k uses `series.shift(k)` (past observations at `t - k`).
        - Rolling stats use `series.rolling(window=W, min_periods=1, center=False)`
          (trailing window `[t - W + 1, t]`).
    """
    if sensor_id is None:
        sensor_id = str(speed_df.columns[0])
    if sensor_id not in speed_df.columns:
        raise KeyError(f"Sensor '{sensor_id}' not found in DataFrame columns.")

    series = speed_df[sensor_id].astype(np.float32)
    features: dict[str, pd.Series] = {
        "speed_t": series,
    }

    for lag in lag_steps:
        if lag < 1:
            raise ValueError(f"Lag steps must be >= 1, got {lag}")
        features[f"lag_{lag}"] = series.shift(int(lag))

    for window_min in rolling_window_minutes:
        steps = minutes_to_steps(float(window_min), sampling_interval_minutes)
        win_label = f"{int(window_min)}m"
        rolling = series.rolling(window=steps, min_periods=1, center=False)
        features[f"roll_mean_{win_label}"] = rolling.mean().astype(np.float32)
        features[f"roll_std_{win_label}"] = rolling.std(ddof=0).fillna(0.0).astype(np.float32)
        features[f"roll_min_{win_label}"] = rolling.min().astype(np.float32)
        features[f"roll_max_{win_label}"] = rolling.max().astype(np.float32)

    result = pd.DataFrame(features, index=speed_df.index)
    # Join temporal features computed at timestamp `t`.
    temporal_cols = [
        "hour",
        "day_of_week",
        "is_weekend",
        "is_peak_hour",
        "sin_time_of_day",
        "cos_time_of_day",
        "sin_dow",
        "cos_dow",
    ]
    for col in temporal_cols:
        if col in temporal_df.columns:
            result[col] = temporal_df[col]

    return result
