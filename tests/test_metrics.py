"""Tests for masked evaluation metrics and inverse scaling."""

import numpy as np

from src.models.evaluation.metrics import (
    compute_improvement_over_persistence,
    compute_masked_metrics,
    inverse_scale_speeds,
)
from src.preprocessing.normalization import TrafficScaler


def test_masked_metrics_excludes_missing_and_low_mape():
    y_true = np.array([10.0, 20.0, np.nan, 2.0, 50.0])
    y_pred = np.array([12.0, 18.0, 99.0, 1.0, 50.0])
    mask = np.array([True, True, False, True, True])

    m = compute_masked_metrics(y_true, y_pred, observed_mask=mask, min_speed_for_mape=5.0)
    assert m["n_total"] == 5
    assert m["n_evaluated"] == 4
    assert m["n_excluded_missing"] == 1
    assert np.isclose(m["mae"], (2.0 + 2.0 + 1.0 + 0.0) / 4.0)
    assert m["mape_excluded_count"] == 1  # y_true=2.0 excluded


def test_inverse_scaling_metrics_in_original_units():
    train = np.array([[40.0], [60.0], [80.0]])
    scaler = TrafficScaler("standard", "global").fit(train)
    yt_orig = np.array([50.0, 70.0])
    yp_orig = np.array([55.0, 65.0])
    yp_scaled = scaler.transform(yp_orig)
    yp_restored = inverse_scale_speeds(yp_scaled, scaler)
    m = compute_masked_metrics(yt_orig, yp_restored)
    assert np.isclose(m["mae"], 5.0)


def test_improvement_over_persistence():
    imp = compute_improvement_over_persistence(model_mae=3.0, persistence_mae=4.0, model_rmse=5.0, persistence_rmse=6.0)
    assert imp["mae_delta"] == 1.0
    assert imp["mae_improvement_pct"] == 25.0
