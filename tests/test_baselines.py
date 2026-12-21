"""Tests for naive persistence and historical average baselines."""

import numpy as np

from src.models.baseline.historical_average import HistoricalAverageBaseline
from src.models.baseline.persistence import PersistenceBaseline


def test_persistence_returns_last_observed_value():
    X = np.array([[50.0, 48.0], [62.5, 60.0], [np.nan, 55.0]], dtype=np.float32)
    y = np.array([52.0, 64.0, 56.0], dtype=np.float32)
    model = PersistenceBaseline(last_speed_col_idx=0).fit(X, y)
    preds = model.predict(X)
    assert np.isclose(preds[0], 50.0)
    assert np.isclose(preds[1], 62.5)
    assert np.isfinite(preds[2])


def test_historical_average_known_means():
    sensors = np.array([0, 0, 0, 1])
    tow = np.array([10, 10, 11, 10])
    y = np.array([40.0, 60.0, 55.0, 70.0])

    ha = HistoricalAverageBaseline().fit(sensors, tow, y)
    preds = ha.predict(np.array([0, 0, 1, 0]), np.array([10, 11, 10, 99]))
    assert np.isclose(preds[0], 50.0)  # mean(40, 60)
    assert np.isclose(preds[1], 55.0)
    assert np.isclose(preds[2], 70.0)
    assert np.isclose(preds[3], np.mean([40.0, 60.0, 55.0]))  # sensor fallback
