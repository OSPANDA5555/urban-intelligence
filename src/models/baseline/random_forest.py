"""Random Forest Regressor wrapper."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor


class RandomForestModel:
    """Bounded Random Forest Regressor with safe missing-input handling."""

    name = "random_forest"

    def __init__(
        self,
        n_estimators: int = 40,
        max_depth: int = 10,
        min_samples_split: int = 10,
        min_samples_leaf: int = 5,
        n_jobs: int = 4,
        random_state: int = 42,
    ) -> None:
        self.estimator = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            n_jobs=n_jobs,
            random_state=random_state,
        )
        self.feature_medians: np.ndarray | None = None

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

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "RandomForestModel":
        X_clean = self._fill_missing(X_train, fit=True)
        self.estimator.fit(X_clean, np.asarray(y_train, dtype=np.float32))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_clean = self._fill_missing(X, fit=False)
        return self.estimator.predict(X_clean).astype(np.float32)

    @property
    def feature_importances_(self) -> np.ndarray:
        return self.estimator.feature_importances_
