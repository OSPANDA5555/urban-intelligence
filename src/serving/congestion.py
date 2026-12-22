"""Standalone dataset-relative congestion classifier (separate from ML models)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class CongestionClassifier:
    """Classifies predicted speeds relative to per-sensor training free-flow speed."""

    def __init__(self, reference_data: dict[str, Any]) -> None:
        self.basis: str = str(reference_data["basis"])
        self.threshold_version: str = str(reference_data["threshold_version"])
        self.thresholds: dict[str, float] = {
            k: float(v) for k, v in reference_data["thresholds"].items()
        }
        self.free_flow_by_sensor: dict[str, float] = {
            str(k): float(v)
            for k, v in reference_data["sensor_free_flow_speed"].items()
        }

    @classmethod
    def from_json(cls, path: str | Path) -> "CongestionClassifier":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data)

    def classify(self, sensor_id: str, speed: float) -> dict[str, Any]:
        """Classify a speed reading for `sensor_id` into low/moderate/high/severe."""
        ff = self.free_flow_by_sensor.get(str(sensor_id))
        if ff is None or ff <= 0.0:
            return {
                "category": None,
                "reason": f"No training free-flow speed reference available for sensor '{sensor_id}'.",
                "basis": self.basis,
                "threshold_version": self.threshold_version,
            }

        ratio = float(speed) / ff
        if ratio < self.thresholds["severe_max_ratio"]:
            category = "severe"
        elif ratio < self.thresholds["high_max_ratio"]:
            category = "high"
        elif ratio < self.thresholds["moderate_max_ratio"]:
            category = "moderate"
        else:
            category = "low"

        return {
            "category": category,
            "free_flow_ratio": round(ratio, 4),
            "reference_free_flow_speed": round(ff, 2),
            "basis": self.basis,
            "threshold_version": self.threshold_version,
        }
