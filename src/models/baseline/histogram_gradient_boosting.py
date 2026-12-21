"""HistGradientBoosting Regressor wrapper."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


class HistGradientBoostingModel:
    """Scikit-learn HistGradientBoostingRegressor with native NaN handling."""

    name = "hist_gradient_boosting"

    def __init__(
        self,
        max_iter: int = 150,
        max_depth: int = 6,
        learning_rate: float = 0.08,
        min_samples_leaf: int = 30,
        l2_regularization: float = 0.1,
        early_stopping: bool = True,
        random_state: int = 42,
    ) -> None:
        self.estimator = HistGradientBoostingRegressor(
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=learning_rate,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            early_stopping=early_stopping,
            random_state=random_state,
        )

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> "HistGradientBoostingModel":
        self.estimator.fit(
            np.asarray(X_train, dtype=np.float32),
            np.asarray(y_train, dtype=np.float32),
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.estimator.predict(np.asarray(X, dtype=np.float32)).astype(np.float32)
