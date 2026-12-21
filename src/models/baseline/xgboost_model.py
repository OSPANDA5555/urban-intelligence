"""XGBoost Regressor wrapper with native JSON/UBJ saving and early stopping."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xgboost as xgb


class XGBoostModel:
    """XGBoost Regressor with native NaN handling and validation early stopping."""

    name = "xgboost"

    def __init__(
        self,
        n_estimators: int = 150,
        max_depth: int = 6,
        learning_rate: float = 0.08,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.1,
        reg_lambda: float = 1.0,
        early_stopping_rounds: int | None = 20,
        n_jobs: int = 4,
        random_state: int = 42,
    ) -> None:
        self.early_stopping_rounds = early_stopping_rounds
        self.estimator = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            early_stopping_rounds=early_stopping_rounds,
            tree_method="hist",
            n_jobs=n_jobs,
            random_state=random_state,
            eval_metric="mae",
        )

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "XGBoostModel":
        X_tr = np.asarray(X_train, dtype=np.float32)
        y_tr = np.asarray(y_train, dtype=np.float32)
        if X_val is not None and y_val is not None and self.early_stopping_rounds:
            self.estimator.fit(
                X_tr,
                y_tr,
                eval_set=[(np.asarray(X_val, dtype=np.float32), np.asarray(y_val, dtype=np.float32))],
                verbose=False,
            )
        else:
            self.estimator.set_params(early_stopping_rounds=None)
            self.estimator.fit(X_tr, y_tr, verbose=False)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.estimator.predict(np.asarray(X, dtype=np.float32)).astype(np.float32)

    def save_native(self, path: str | Path) -> None:
        self.estimator.save_model(str(path))

    @property
    def feature_importances_(self) -> np.ndarray:
        return self.estimator.feature_importances_
