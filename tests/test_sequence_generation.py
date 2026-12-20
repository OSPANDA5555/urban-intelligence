"""Tests for on-the-fly sequence generation and horizon derivation."""

import numpy as np
import pandas as pd

from src.features.sequence_generator import HorizonSpec, TrafficWindowDataset


def test_horizon_spec_derives_steps_from_interval():
    spec = HorizonSpec.from_minutes([15, 30, 60], sampling_interval_minutes=5.0)
    assert spec.horizon_steps == (3, 6, 12)
    assert spec.max_horizon_steps == 12
    assert spec.to_dict()["horizon_target_indices_0based"] == [2, 5, 11]


def test_window_dataset_shapes_and_alignment():
    n_time, n_sensors, n_feat = 40, 4, 6
    features = np.arange(n_time * n_sensors * n_feat, dtype=np.float32).reshape(n_time, n_sensors, n_feat)
    targets = np.arange(n_time * n_sensors, dtype=np.float32).reshape(n_time, n_sensors)
    mask = np.ones((n_time, n_sensors), dtype=bool)
    ts = pd.date_range("2020-01-01", periods=n_time, freq="5min").strftime("%Y-%m-%dT%H:%M:%S").to_numpy()
    sensors = ["s0", "s1", "s2", "s3"]

    ds = TrafficWindowDataset(features, targets, mask, ts, sensors, input_steps=12, horizon_steps=12)
    assert len(ds) == 40 - 12 - 12 + 1  # 17 windows

    x, y, m, anchor_ts = ds[0]
    assert x.shape == (12, 4, 6)
    assert y.shape == (12, 4)
    assert m.shape == (12, 4)
    assert anchor_ts == ts[11]
    assert np.array_equal(y[0], targets[12])
    assert np.array_equal(y[11], targets[23])


def test_window_boundary_isolation():
    """Verify no window's input or target indices ever cross split bounds."""
    split_len = 30
    features = np.zeros((split_len, 2, 6), dtype=np.float32)
    targets = np.zeros((split_len, 2), dtype=np.float32)
    mask = np.ones((split_len, 2), dtype=bool)
    ts = pd.date_range("2020-01-01", periods=split_len, freq="5min").to_numpy()

    ds = TrafficWindowDataset(features, targets, mask, ts, ["a", "b"], input_steps=12, horizon_steps=12)
    for i in range(len(ds)):
        (in_start, in_end), (tgt_start, tgt_end) = ds.get_window_bounds(i)
        assert 0 <= in_start < in_end <= split_len
        assert in_end == tgt_start
        assert tgt_start < tgt_end <= split_len
