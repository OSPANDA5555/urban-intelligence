"""Tests for temporal and causal historical feature engineering."""

import numpy as np
import pandas as pd

from src.features.historical_features import build_tabular_historical_features
from src.features.temporal_features import (
    SEQUENCE_FEATURE_NAMES,
    build_sequence_feature_tensor,
    extract_temporal_features,
)


def test_temporal_features_and_peak_hours():
    idx = pd.DatetimeIndex(
        [
            "2020-01-06 08:00:00",  # Monday AM peak
            "2020-01-06 12:00:00",  # Monday midday
            "2020-01-06 17:30:00",  # Monday PM peak
            "2020-01-11 08:00:00",  # Saturday (weekend, not peak)
        ]
    )
    tf = extract_temporal_features(idx, am_peak_hours=(7, 10), pm_peak_hours=(16, 19), sampling_interval_minutes=5.0)
    assert tf["is_peak_hour"].tolist() == [1.0, 0.0, 1.0, 0.0]
    assert tf["is_weekend"].tolist() == [0.0, 0.0, 0.0, 1.0]
    assert tf["time_interval"].tolist() == [96, 144, 210, 96]
    assert np.allclose(tf["sin_time_of_day"] ** 2 + tf["cos_time_of_day"] ** 2, 1.0, atol=1e-5)


def test_sequence_feature_tensor_shape_and_dtype():
    idx = pd.date_range("2020-01-01", periods=10, freq="5min")
    tf = extract_temporal_features(idx)
    speed = np.ones((10, 3), dtype=np.float32)
    mask = np.ones((10, 3), dtype=bool)
    tensor = build_sequence_feature_tensor(speed, mask, tf)

    assert tensor.shape == (10, 3, len(SEQUENCE_FEATURE_NAMES))
    assert tensor.dtype == np.float32


def test_historical_lags_and_trailing_rolling():
    idx = pd.date_range("2020-01-01", periods=6, freq="5min")
    df = pd.DataFrame({"s1": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]}, index=idx)
    tf = extract_temporal_features(idx)
    tab = build_tabular_historical_features(
        df,
        tf,
        lag_steps=[1, 2, 3],
        rolling_window_minutes=[15],
        sampling_interval_minutes=5.0,
        sensor_id="s1",
    )
    assert tab.iloc[3]["lag_1"] == 30.0
    assert tab.iloc[3]["lag_2"] == 20.0
    assert tab.iloc[3]["lag_3"] == 10.0
    # 15 min / 5 min = 3 steps trailing window at index 3 -> [20, 30, 40]
    assert np.isclose(tab.iloc[3]["roll_mean_15m"], 30.0)
    assert np.isclose(tab.iloc[3]["roll_min_15m"], 20.0)
    assert np.isclose(tab.iloc[3]["roll_max_15m"], 40.0)


def test_future_perturbation_no_leakage():
    """Modify all values after time t and assert EVERY feature at t is unchanged."""
    idx = pd.date_range("2020-01-01", periods=30, freq="5min")
    rng = np.random.default_rng(123)
    base_df = pd.DataFrame({"s1": rng.uniform(30, 70, size=30)}, index=idx)
    perturbed_df = base_df.copy()
    t = 15
    perturbed_df.iloc[t + 1 :, 0] = 999.0

    tf = extract_temporal_features(idx)
    feat_base = build_tabular_historical_features(base_df, tf, lag_steps=[1, 2, 3], rolling_window_minutes=[15, 30], sampling_interval_minutes=5.0, sensor_id="s1")
    feat_pert = build_tabular_historical_features(perturbed_df, tf, lag_steps=[1, 2, 3], rolling_window_minutes=[15, 30], sampling_interval_minutes=5.0, sensor_id="s1")

    pd.testing.assert_series_equal(feat_base.iloc[t], feat_pert.iloc[t])
    pd.testing.assert_frame_equal(feat_base.iloc[: t + 1], feat_pert.iloc[: t + 1])
