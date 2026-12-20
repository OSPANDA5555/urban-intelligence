"""Leakage-safe traffic speed normalization (JSON-persisted, no pickle/joblib)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class TrafficScaler:
    """Standard or MinMax scaler fitted on OBSERVED training values only.

    Supports both global and per-sensor scaling and handles constant-valued
    arrays safely via `epsilon`. Parameters are stored as plain JSON.
    """

    def __init__(
        self,
        method: str = "standard",
        scope: str = "global",
        epsilon: float = 1e-8,
    ) -> None:
        if method not in ("standard", "minmax"):
            raise ValueError(f"Unsupported method '{method}'. Use 'standard' or 'minmax'.")
        if scope not in ("global", "per_sensor"):
            raise ValueError(f"Unsupported scope '{scope}'. Use 'global' or 'per_sensor'.")
        self.method = method
        self.scope = scope
        self.epsilon = float(epsilon)
        self.params: dict[str, Any] = {}
        self.is_fitted = False

    def fit(
        self,
        train_values: np.ndarray,
        train_observed_mask: np.ndarray | None = None,
    ) -> "TrafficScaler":
        """Fit scaler strictly on observed entries of `train_values` (time, sensors)."""
        arr = np.asarray(train_values, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array (time, sensors), got shape {arr.shape}")

        if train_observed_mask is None:
            mask = ~np.isnan(arr)
        else:
            mask = np.asarray(train_observed_mask, dtype=bool) & (~np.isnan(arr))
            if mask.shape != arr.shape:
                raise ValueError(
                    f"Mask shape {mask.shape} does not match values shape {arr.shape}"
                )

        if self.scope == "global":
            observed = arr[mask]
            if observed.size == 0:
                raise ValueError("Cannot fit scaler: no observed training values.")
            if self.method == "standard":
                mean = float(np.mean(observed))
                std = float(np.std(observed))
                safe_std = std if std > self.epsilon else 1.0
                self.params = {"mean": mean, "std": safe_std, "raw_std": std}
            else:
                vmin = float(np.min(observed))
                vmax = float(np.max(observed))
                vrange = vmax - vmin
                safe_range = vrange if vrange > self.epsilon else 1.0
                self.params = {"min": vmin, "max": vmax, "range": safe_range, "raw_range": vrange}
        else:
            n_sensors = arr.shape[1]
            masked = np.where(mask, arr, np.nan)
            with np.errstate(all="ignore"):
                if self.method == "standard":
                    means = np.nanmean(masked, axis=0)
                    stds = np.nanstd(masked, axis=0)
                    means = np.where(np.isnan(means), 0.0, means)
                    raw_stds = np.where(np.isnan(stds), 0.0, stds)
                    safe_stds = np.where(raw_stds > self.epsilon, raw_stds, 1.0)
                    self.params = {
                        "mean": means.tolist(),
                        "std": safe_stds.tolist(),
                        "raw_std": raw_stds.tolist(),
                        "n_sensors": n_sensors,
                    }
                else:
                    mins = np.nanmin(masked, axis=0)
                    maxs = np.nanmax(masked, axis=0)
                    mins = np.where(np.isnan(mins), 0.0, mins)
                    maxs = np.where(np.isnan(maxs), 0.0, maxs)
                    raw_ranges = maxs - mins
                    safe_ranges = np.where(raw_ranges > self.epsilon, raw_ranges, 1.0)
                    self.params = {
                        "min": mins.tolist(),
                        "max": maxs.tolist(),
                        "range": safe_ranges.tolist(),
                        "raw_range": raw_ranges.tolist(),
                        "n_sensors": n_sensors,
                    }

        self.is_fitted = True
        logger.info("Fitted TrafficScaler(method=%s, scope=%s)", self.method, self.scope)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        """Transform numeric speed values (preserving NaN positions)."""
        if not self.is_fitted:
            raise RuntimeError("TrafficScaler must be fitted before transform().")
        arr = np.asarray(values, dtype=np.float64)

        if self.method == "standard":
            mean = np.asarray(self.params["mean"], dtype=np.float64)
            std = np.asarray(self.params["std"], dtype=np.float64)
            return (arr - mean) / std
        else:
            vmin = np.asarray(self.params["min"], dtype=np.float64)
            vrange = np.asarray(self.params["range"], dtype=np.float64)
            return (arr - vmin) / vrange

    def inverse_transform(self, scaled_values: np.ndarray) -> np.ndarray:
        """Convert scaled values back to original units (preserving NaN positions)."""
        if not self.is_fitted:
            raise RuntimeError("TrafficScaler must be fitted before inverse_transform().")
        arr = np.asarray(scaled_values, dtype=np.float64)

        if self.method == "standard":
            mean = np.asarray(self.params["mean"], dtype=np.float64)
            std = np.asarray(self.params["std"], dtype=np.float64)
            return arr * std + mean
        else:
            vmin = np.asarray(self.params["min"], dtype=np.float64)
            vrange = np.asarray(self.params["range"], dtype=np.float64)
            return arr * vrange + vmin

    def to_dict(self) -> dict[str, Any]:
        """Serialize scaler metadata and parameters to a JSON-compatible dict."""
        if not self.is_fitted:
            raise RuntimeError("Cannot serialize an unfitted TrafficScaler.")
        return {
            "method": self.method,
            "scope": self.scope,
            "epsilon": self.epsilon,
            "params": self.params,
        }

    def save_json(self, path: str | Path) -> Path:
        """Save scaler parameters to JSON (never pickle/joblib)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> "TrafficScaler":
        """Load scaler parameters from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        scaler = cls(
            method=data["method"],
            scope=data["scope"],
            epsilon=data["epsilon"],
        )
        scaler.params = data["params"]
        scaler.is_fitted = True
        return scaler
