"""Tests for initialization, fitting, and prediction shapes of all learned models."""

import numpy as np

from src.models.baseline.histogram_gradient_boosting import HistGradientBoostingModel
from src.models.baseline.linear_regression import LinearRegressionModel
from src.models.baseline.random_forest import RandomForestModel
from src.models.baseline.xgboost_model import XGBoostModel


def _synthetic_xy(n_rows: int = 80, n_feat: int = 8):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n_rows, n_feat)).astype(np.float32)
    y = (3.0 * X[:, 0] - 1.5 * X[:, 1] + 50.0 + rng.normal(scale=0.5, size=n_rows)).astype(np.float32)
    # Inject a few NaNs to verify missing-input handling.
    X[5, 2] = np.nan
    X[10, 0] = np.nan
    return X, y


def test_linear_regression_shape_and_nan_handling():
    X, y = _synthetic_xy()
    m = LinearRegressionModel().fit(X[:60], y[:60])
    preds = m.predict(X[60:])
    assert preds.shape == (20,)
    assert np.all(np.isfinite(preds))


def test_random_forest_shape_and_nan_handling():
    X, y = _synthetic_xy()
    m = RandomForestModel(n_estimators=10, max_depth=5, min_samples_split=4, min_samples_leaf=2, n_jobs=1, random_state=42).fit(X[:60], y[:60])
    preds = m.predict(X[60:])
    assert preds.shape == (20,)
    assert np.all(np.isfinite(preds))


def test_xgboost_shape_and_early_stopping():
    X, y = _synthetic_xy(120)
    m = XGBoostModel(n_estimators=20, max_depth=3, learning_rate=0.1, early_stopping_rounds=5, n_jobs=1, random_state=42)
    m.fit(X[:80], y[:80], X[80:100], y[80:100])
    preds = m.predict(X[100:])
    assert preds.shape == (20,)
    assert np.all(np.isfinite(preds))


def test_hist_gradient_boosting_shape_and_nan_handling():
    X, y = _synthetic_xy(120)
    m = HistGradientBoostingModel(max_iter=20, max_depth=4, min_samples_leaf=5, early_stopping=False, random_state=42).fit(X[:80], y[:80])
    preds = m.predict(X[80:])
    assert preds.shape == (40,)
    assert np.all(np.isfinite(preds))
