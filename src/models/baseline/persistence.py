"""Persistence baseline: predicts the latest observed speed reading."""

from __future__ import annotations

from typing import Any

import numpy as np


class PersistenceBaseline:
    """Predicts future speed equals the most recent reading at time `t`."""

    name = "persistence"

    def __init__(self, last_speed_col_idx: int = 0) -> None:
        self.last_speed_col_idx = int(last_speed_col_idx)
        self.fallback_value: float = 0.0

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "PersistenceBaseline":
        valid = y_train[np.isfinite(y_train)]
        self.fallback_value = float(np.mean(valid)) if valid.size else 0.0
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        last_vals = np.asarray(X[:, self.last_speed_col_idx], dtype=np.float32)
        return np.where(np.isfinite(last_vals), last_vals, self.fallback_value).astype(
            np.float32
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "last_speed_col_idx": self.last_speed_col_idx,
            "fallback_value": self.fallback_value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PersistenceBaseline":
        obj = cls(last_speed_col_idx=data["last_speed_col_idx"])
        obj.fallback_value = float(data["fallback_value"])
        return obj
