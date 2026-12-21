"""Linear Regression baseline with JSON coefficient persistence."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LinearRegression


class LinearRegressionModel:
    """Ordinary least squares baseline with median imputation for missing inputs."""

    name = "linear_regression"

    def __init__(self) -> None:
        self.estimator = LinearRegression()
        self.feature_medians: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def _fill_missing(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if fit:
            with np.errstate(all="ignore"):
                med = np.nanmedian(arr, axis=0)
            self.feature_medians = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
        assert self.feature_medians is not None
        if np.isnan(arr).any():
            arr = np.where(np.isnan(arr), self.feature_medians[None, :], arr)
        return arr

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "LinearRegressionModel":
        X_clean = self._fill_missing(X_train, fit=True)
        y_clean = np.asarray(y_train, dtype=np.float32)
        self.estimator.fit(X_clean, y_clean)
        self.coef_ = self.estimator.coef_.astype(np.float64)
        self.intercept_ = float(self.estimator.intercept_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("LinearRegressionModel must be fitted before predict().")
        X_clean = self._fill_missing(X, fit=False)
        return (X_clean @ self.coef_.astype(np.float32) + np.float32(self.intercept_)).astype(
            np.float32
        )

    def to_dict(self) -> dict[str, Any]:
        if self.coef_ is None or self.feature_medians is None:
            raise RuntimeError("Cannot serialize unfitted LinearRegressionModel.")
        return {
            "coef": self.coef_.tolist(),
            "intercept": self.intercept_,
            "feature_medians": self.feature_medians.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LinearRegressionModel":
        obj = cls()
        obj.coef_ = np.asarray(data["coef"], dtype=np.float64)
        obj.intercept_ = float(data["intercept"])
        obj.feature_medians = np.asarray(data["feature_medians"], dtype=np.float32)
        return obj
