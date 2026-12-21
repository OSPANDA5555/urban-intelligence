"""Historical average baseline: mean speed per (sensor, time-of-week slot)."""

from __future__ import annotations

from typing import Any

import numpy as np


class HistoricalAverageBaseline:
    """Predicts future speed using training-split mean per (sensor_idx, time_of_week)."""

    name = "historical_average"

    def __init__(self) -> None:
        self.global_mean: float = 0.0
        self.table: dict[str, float] = {}
        self.sensor_means: dict[str, float] = {}

    def fit(
        self,
        sensor_indices: np.ndarray,
        time_of_week_slots: np.ndarray,
        y_train: np.ndarray,
    ) -> "HistoricalAverageBaseline":
        s_idx = np.asarray(sensor_indices, dtype=np.int32).ravel()
        tow = np.asarray(time_of_week_slots, dtype=np.int32).ravel()
        y = np.asarray(y_train, dtype=np.float64).ravel()

        valid = np.isfinite(y)
        s_idx, tow, y = s_idx[valid], tow[valid], y[valid]
        if y.size == 0:
            raise ValueError("No valid training targets for HistoricalAverageBaseline.")

        self.global_mean = float(np.mean(y))

        # Vectorized aggregation via combined integer key (sensor_idx * 10000 + tow_slot).
        keys = s_idx.astype(np.int64) * 10000 + tow.astype(np.int64)
        uniq_keys, inv = np.unique(keys, return_inverse=True)
        sums = np.bincount(inv, weights=y)
        counts = np.bincount(inv)
        means = sums / np.maximum(counts, 1)
        self.table = {str(int(k)): float(m) for k, m in zip(uniq_keys, means)}

        uniq_s, inv_s = np.unique(s_idx, return_inverse=True)
        s_sums = np.bincount(inv_s, weights=y)
        s_counts = np.bincount(inv_s)
        s_means = s_sums / np.maximum(s_counts, 1)
        self.sensor_means = {str(int(s)): float(m) for s, m in zip(uniq_s, s_means)}
        return self

    def predict(
        self,
        sensor_indices: np.ndarray,
        time_of_week_slots: np.ndarray,
    ) -> np.ndarray:
        s_idx = np.asarray(sensor_indices, dtype=np.int32).ravel()
        tow = np.asarray(time_of_week_slots, dtype=np.int32).ravel()
        keys = s_idx.astype(np.int64) * 10000 + tow.astype(np.int64)

        preds = np.empty(keys.shape[0], dtype=np.float32)
        for i, (k, s) in enumerate(zip(keys, s_idx)):
            val = self.table.get(str(int(k)))
            if val is None:
                val = self.sensor_means.get(str(int(s)), self.global_mean)
            preds[i] = val
        return preds

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_mean": self.global_mean,
            "sensor_means": self.sensor_means,
            "table": self.table,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HistoricalAverageBaseline":
        obj = cls()
        obj.global_mean = float(data["global_mean"])
        obj.sensor_means = {str(k): float(v) for k, v in data["sensor_means"].items()}
        obj.table = {str(k): float(v) for k, v in data["table"].items()}
        return obj
