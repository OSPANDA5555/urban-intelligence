"""Tests for Phase 3 tabular dataset builder and training pipeline."""

import numpy as np
import pandas as pd

from src.models.training.trainer import (
    build_tabular_split,
    compute_train_sensor_stats,
    get_feature_names_and_groups,
)
from src.preprocessing.normalization import TrafficScaler


def test_build_tabular_split_excludes_missing_targets():
    n_time, n_sensors = 40, 3
    rng = np.random.default_rng(42)
    raw = rng.uniform(40.0, 70.0, size=(n_time, n_sensors)).astype(np.float32)
    obs = np.ones((n_time, n_sensors), dtype=bool)
    # Mark 2 target positions missing.
    obs[20, 1] = False
    obs[25, 2] = False
    tgt = np.where(obs, raw, np.nan).astype(np.float32)

    scaler = TrafficScaler("standard", "global").fit(raw, obs)
    scaled = scaler.transform(raw).astype(np.float32)
    feat = np.zeros((n_time, n_sensors, 6), dtype=np.float32)
    feat[:, :, 0] = scaled
    feat[:, :, 5] = obs.astype(np.float32)
    ts = pd.date_range("2020-01-01", periods=n_time, freq="5min").strftime("%Y-%m-%dT%H:%M:%S").to_numpy(dtype="U19")
    s_mean, s_std = compute_train_sensor_stats(tgt, obs)

    data = build_tabular_split(
        split_features=feat,
        split_targets_raw=tgt,
        split_observed_mask=obs,
        split_timestamps_str=ts,
        scaler=scaler,
        horizon_steps=3,
        lag_steps=[1, 2, 3],
        rolling_window_minutes=[15],
        sampling_interval_minutes=5.0,
        sensor_train_mean=s_mean,
        sensor_train_std=s_std,
    )
    names, _ = get_feature_names_and_groups([1, 2, 3], [15], True, True)
    assert data.X.shape[1] == len(names)
    assert data.X.dtype == np.float32
    assert data.n_excluded_missing_targets == 2
    assert np.all(np.isfinite(data.y_original))
