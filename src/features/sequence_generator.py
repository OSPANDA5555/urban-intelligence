"""Lightweight on-the-fly sequence window dataset (no giant materialized arrays)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.utils.preprocessing_config import minutes_to_steps


@dataclass(frozen=True)
class HorizonSpec:
    """Mapping from forecast horizon minutes to 0-based target step indices."""

    sampling_interval_minutes: float
    horizons_minutes: tuple[int, ...]
    horizon_steps: tuple[int, ...]
    max_horizon_steps: int

    @classmethod
    def from_minutes(
        cls,
        horizons_minutes: list[int] | tuple[int, ...],
        sampling_interval_minutes: float,
    ) -> "HorizonSpec":
        steps = tuple(
            minutes_to_steps(float(h), sampling_interval_minutes)
            for h in horizons_minutes
        )
        if not steps:
            raise ValueError("horizons_minutes must be non-empty.")
        return cls(
            sampling_interval_minutes=float(sampling_interval_minutes),
            horizons_minutes=tuple(int(h) for h in horizons_minutes),
            horizon_steps=steps,
            max_horizon_steps=max(steps),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sampling_interval_minutes": self.sampling_interval_minutes,
            "horizons_minutes": list(self.horizons_minutes),
            "horizon_steps": list(self.horizon_steps),
            "horizon_target_indices_0based": [s - 1 for s in self.horizon_steps],
            "max_horizon_steps": self.max_horizon_steps,
        }


class TrafficWindowDataset:
    """On-the-fly sliding-window view over a SINGLE chronological split.

    Guarantees:
    - Windows never cross the boundaries of the provided split arrays.
    - Input window covers `[anchor - input_steps + 1, anchor]` (inclusive).
    - Target window covers `[anchor + 1, anchor + max_horizon_steps]` (inclusive).
    - Targets are raw (never imputed) and returned with their observed mask.
    """

    def __init__(
        self,
        features: np.ndarray,
        targets_raw: np.ndarray,
        observed_mask: np.ndarray,
        timestamps: np.ndarray,
        sensor_ids: list[str],
        input_steps: int,
        horizon_steps: int,
    ) -> None:
        if features.ndim != 3:
            raise ValueError(
                f"features must be 3D (time, sensors, features), got {features.shape}"
            )
        n_time, n_sensors, _ = features.shape
        if targets_raw.shape != (n_time, n_sensors):
            raise ValueError(
                f"targets_raw shape {targets_raw.shape} != ({n_time}, {n_sensors})"
            )
        if observed_mask.shape != (n_time, n_sensors):
            raise ValueError(
                f"observed_mask shape {observed_mask.shape} != ({n_time}, {n_sensors})"
            )
        if len(timestamps) != n_time:
            raise ValueError(
                f"timestamps length {len(timestamps)} != n_time {n_time}"
            )
        if len(sensor_ids) != n_sensors:
            raise ValueError(
                f"sensor_ids length {len(sensor_ids)} != n_sensors {n_sensors}"
            )
        if input_steps < 1 or horizon_steps < 1:
            raise ValueError("input_steps and horizon_steps must both be >= 1.")

        min_required = input_steps + horizon_steps
        if n_time < min_required:
            raise ValueError(
                f"Split length ({n_time}) is shorter than input_steps + horizon_steps ({min_required})."
            )

        self.features = features
        self.targets_raw = targets_raw
        self.observed_mask = observed_mask
        self.timestamps = timestamps
        self.sensor_ids = list(sensor_ids)
        self.input_steps = int(input_steps)
        self.horizon_steps = int(horizon_steps)

        # Valid anchor indices `t` inside this split:
        #   input slice:  [t - input_steps + 1, t + 1)
        #   target slice: [t + 1, t + 1 + horizon_steps)
        self._first_anchor = self.input_steps - 1
        self._last_anchor_exclusive = n_time - self.horizon_steps
        self._length = self._last_anchor_exclusive - self._first_anchor

    def __len__(self) -> int:
        return self._length

    def anchor_index(self, sample_idx: int) -> int:
        """Return the split-local anchor index `t` for sample_idx."""
        if sample_idx < 0:
            sample_idx += self._length
        if sample_idx < 0 or sample_idx >= self._length:
            raise IndexError(f"sample_idx {sample_idx} out of range [0, {self._length})")
        return self._first_anchor + sample_idx

    def get_window_bounds(self, sample_idx: int) -> tuple[tuple[int, int], tuple[int, int]]:
        """Return ((in_start, in_end_excl), (tgt_start, tgt_end_excl)) inside split."""
        anchor = self.anchor_index(sample_idx)
        return (anchor - self.input_steps + 1, anchor + 1), (
            anchor + 1,
            anchor + 1 + self.horizon_steps,
        )

    def __getitem__(
        self, sample_idx: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any]:
        """Return (x, y_raw, y_observed_mask, anchor_timestamp) on the fly."""
        (in_start, in_end), (tgt_start, tgt_end) = self.get_window_bounds(sample_idx)
        x = self.features[in_start:in_end]
        y_raw = self.targets_raw[tgt_start:tgt_end]
        y_mask = self.observed_mask[tgt_start:tgt_end]
        anchor_ts = self.timestamps[in_end - 1]
        return x, y_raw, y_mask, anchor_ts
