"""Deterministic temporal feature extraction for traffic time series."""

from __future__ import annotations

import numpy as np
import pandas as pd

SEQUENCE_FEATURE_NAMES = (
    "speed_scaled",
    "sin_time_of_day",
    "cos_time_of_day",
    "dow_sin",
    "is_weekend",
    "observed_mask",
)


def extract_temporal_features(
    index: pd.DatetimeIndex,
    am_peak_hours: tuple[int, int] | list[int] = (7, 10),
    pm_peak_hours: tuple[int, int] | list[int] = (16, 19),
    sampling_interval_minutes: float = 5.0,
) -> pd.DataFrame:
    """Extract calendar, peak-hour, and cyclical encodings from a DatetimeIndex.

    All features at timestamp `t` depend strictly on `t` itself (zero leakage).
    Peak-hour ranges are half-open: `[start_hour, end_hour)`.
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError(f"Expected DatetimeIndex, got {type(index).__name__}")

    hour = index.hour.to_numpy(dtype=np.int32)
    minute = index.minute.to_numpy(dtype=np.int32)
    day_of_week = index.day_of_week.to_numpy(dtype=np.int32)
    month = index.month.to_numpy(dtype=np.int32)
    is_weekend = (day_of_week >= 5).astype(np.float32)

    minutes_since_midnight = (hour * 60 + minute).astype(np.float64)
    time_interval = (minutes_since_midnight / sampling_interval_minutes).astype(np.int32)

    am_start, am_end = int(am_peak_hours[0]), int(am_peak_hours[1])
    pm_start, pm_end = int(pm_peak_hours[0]), int(pm_peak_hours[1])
    is_weekday = day_of_week < 5
    in_am_peak = (hour >= am_start) & (hour < am_end)
    in_pm_peak = (hour >= pm_start) & (hour < pm_end)
    is_peak_hour = (is_weekday & (in_am_peak | in_pm_peak)).astype(np.float32)

    # Cyclical encodings.
    tod_angle = 2.0 * np.pi * minutes_since_midnight / 1440.0
    sin_time_of_day = np.sin(tod_angle).astype(np.float32)
    cos_time_of_day = np.cos(tod_angle).astype(np.float32)

    hour_angle = 2.0 * np.pi * hour / 24.0
    sin_hour = np.sin(hour_angle).astype(np.float32)
    cos_hour = np.cos(hour_angle).astype(np.float32)

    dow_angle = 2.0 * np.pi * day_of_week / 7.0
    sin_dow = np.sin(dow_angle).astype(np.float32)
    cos_dow = np.cos(dow_angle).astype(np.float32)

    return pd.DataFrame(
        {
            "hour": hour,
            "day_of_week": day_of_week,
            "month": month,
            "time_interval": time_interval,
            "is_weekend": is_weekend,
            "is_peak_hour": is_peak_hour,
            "sin_hour": sin_hour,
            "cos_hour": cos_hour,
            "sin_time_of_day": sin_time_of_day,
            "cos_time_of_day": cos_time_of_day,
            "sin_dow": sin_dow,
            "cos_dow": cos_dow,
        },
        index=index,
    )


def build_sequence_feature_tensor(
    speed_scaled: np.ndarray,
    observed_mask: np.ndarray,
    temporal_df: pd.DataFrame,
) -> np.ndarray:
    """Assemble float32 sequence feature tensor of shape (time, sensors, features).

    Channels (matching `SEQUENCE_FEATURE_NAMES`):
        0: speed_scaled      (normalized on observed training data only)
        1: sin_time_of_day   (unscaled cyclical encoding)
        2: cos_time_of_day   (unscaled cyclical encoding)
        3: dow_sin           (unscaled cyclical day-of-week encoding)
        4: is_weekend        (unscaled binary flag)
        5: observed_mask     (unscaled binary observed/missing indicator)
    """
    n_time, n_sensors = speed_scaled.shape
    if observed_mask.shape != (n_time, n_sensors):
        raise ValueError(
            f"observed_mask shape {observed_mask.shape} != speed_scaled shape {(n_time, n_sensors)}"
        )
    if len(temporal_df) != n_time:
        raise ValueError(
            f"temporal_df length {len(temporal_df)} != n_time {n_time}"
        )

    tensor = np.empty((n_time, n_sensors, len(SEQUENCE_FEATURE_NAMES)), dtype=np.float32)
    tensor[:, :, 0] = np.asarray(speed_scaled, dtype=np.float32)
    tensor[:, :, 1] = temporal_df["sin_time_of_day"].to_numpy(dtype=np.float32)[:, None]
    tensor[:, :, 2] = temporal_df["cos_time_of_day"].to_numpy(dtype=np.float32)[:, None]
    tensor[:, :, 3] = temporal_df["sin_dow"].to_numpy(dtype=np.float32)[:, None]
    tensor[:, :, 4] = temporal_df["is_weekend"].to_numpy(dtype=np.float32)[:, None]
    tensor[:, :, 5] = np.asarray(observed_mask, dtype=np.float32)
    return tensor
