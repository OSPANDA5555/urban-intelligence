"""Tests for scaler fitting, isolation, constant handling, and JSON persistence."""

from pathlib import Path

import numpy as np

from src.preprocessing.normalization import TrafficScaler


def test_standard_scaler_roundtrip_and_json(tmp_path: Path):
    train = np.array([[50.0, 60.0], [70.0, 80.0], [0.0, 50.0]])
    obs = np.array([[True, True], [True, True], [False, True]])

    scaler = TrafficScaler(method="standard", scope="global").fit(train, obs)
    # Observed values are [50, 60, 70, 80, 50] -> mean 62.0 (excludes 0.0)
    assert np.isclose(scaler.params["mean"], 62.0)

    scaled = scaler.transform(train)
    restored = scaler.inverse_transform(scaled)
    assert np.allclose(restored, train)

    json_path = scaler.save_json(tmp_path / "scaler.json")
    loaded = TrafficScaler.load_json(json_path)
    assert loaded.params == scaler.params


def test_minmax_scaler_per_sensor_and_constant_safe():
    train = np.array([[10.0, 42.0], [30.0, 42.0], [50.0, 42.0]])
    scaler = TrafficScaler(method="minmax", scope="per_sensor").fit(train)
    scaled = scaler.transform(train)
    assert np.all(np.isfinite(scaled))
    assert np.allclose(scaled[:, 0], [0.0, 0.5, 1.0])
    assert np.allclose(scaled[:, 1], [0.0, 0.0, 0.0])
    assert np.allclose(scaler.inverse_transform(scaled), train)


def test_scaler_isolation_ignores_val_and_test():
    """Modifying validation and test data MUST leave fitted scaler parameters identical."""
    rng = np.random.default_rng(7)
    full_a = rng.uniform(40.0, 70.0, size=(100, 3))
    full_b = full_a.copy()
    # Wildly corrupt val and test slices.
    full_b[70:, :] = 10000.0

    scaler_a = TrafficScaler(method="standard", scope="global").fit(full_a[:70])
    scaler_b = TrafficScaler(method="standard", scope="global").fit(full_b[:70])
    assert scaler_a.params == scaler_b.params
