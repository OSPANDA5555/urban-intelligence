"""Continuous forecasting built on top of the Phase 6 PredictionEngine (never duplicated)."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from src.ingestion.validation import local_naive_to_utc
from src.serving.prediction_engine import PredictionEngine, PredictionInputError
from src.storage.repositories import TrafficRepository

logger = logging.getLogger(__name__)


class CompatibilityRefusedError(RuntimeError):
    """Raised when forecasting is requested for an incompatible or observations-only source."""


class ContinuousForecaster:
    """Generates and persists forecasts when a complete grid-aligned window exists."""

    def __init__(
        self,
        repo: TrafficRepository,
        engine: PredictionEngine,
        ingestion_cfg: dict[str, Any],
    ) -> None:
        self.repo = repo
        self.engine = engine
        self.cfg = ingestion_cfg
        self.window_length = int(ingestion_cfg["forecasting"]["window_length"])
        self.horizons = [int(h) for h in ingestion_cfg["forecasting"]["horizons_minutes"]]
        self.sampling_min = int(engine.sampling_min)
        self.freshness_min = int(ingestion_cfg["ingestion"]["freshness_threshold_minutes"])

    def _check_source_allowed(self, source: str) -> None:
        src = self.repo.get_data_source(source)
        if src is None or src["compatibility_status"] != "compatible":
            reason = src["compatibility_reason"] if src else "Source not registered or unverified."
            raise CompatibilityRefusedError(f"Forecasts disabled for {source!r}: {reason}")
        allowed = set(self.cfg["mode"].get("forecast_enabled_for_sources", []))
        if source not in allowed:
            raise CompatibilityRefusedError(
                f"Forecasts disabled for {source!r}: not listed in forecast_enabled_for_sources."
            )

    def _register_models(self) -> dict[int, str]:
        hashes: dict[int, str] = {}
        for h_str, entry in self.engine.manifest["models"].items():
            h_min = int(h_str)
            sha = str(entry["artifact_sha256"])
            hashes[h_min] = sha
            self.repo.register_model_version(
                str(entry["model_name"]), str(entry["model_version"]), h_min, sha
            )
        return hashes

    def _is_grid_aligned(self, window: list[dict[str, Any]]) -> bool:
        if len(window) != self.window_length:
            return False
        expected_delta = timedelta(minutes=self.sampling_min)
        parsed = [
            datetime.fromisoformat(row["timestamp_utc"].replace("Z", "+00:00"))
            for row in window
        ]
        for i in range(1, len(parsed)):
            if parsed[i] - parsed[i - 1] != expected_delta:
                return False
        return True

    def forecast_for_timestamp(
        self,
        mode: str,
        source: str,
        as_of_utc: str,
        sensor_ids: list[str],
        source_timezone: str,
        unit: str,
        reference_clock_utc: str | None = None,
    ) -> int:
        """Forecast all compatible sensors at as_of_utc and store results. Returns inserted count."""
        self._check_source_allowed(source)
        model_hashes = self._register_models()

        # Check freshness against virtual clock (replay) or provided reference clock.
        ref_dt = (
            datetime.fromisoformat(reference_clock_utc.replace("Z", "+00:00"))
            if reference_clock_utc
            else datetime.fromisoformat(as_of_utc.replace("Z", "+00:00"))
        )
        as_of_dt = datetime.fromisoformat(as_of_utc.replace("Z", "+00:00"))
        if (ref_dt - as_of_dt) > timedelta(minutes=self.freshness_min):
            logger.info("Skipping stale window at as_of=%s (ref=%s).", as_of_utc, ref_dt.isoformat())
            return 0

        to_insert: list[dict[str, Any]] = []
        for sid in sensor_ids:
            if sid not in self.engine.valid_sensors:
                continue
            window = self.repo.get_recent_window(mode, source, sid, as_of_utc, self.window_length)
            if not self._is_grid_aligned(window):
                continue
            local_timestamps = [str(w["local_timestamp"]) for w in window]
            speeds: list[float | None] = [
                None if not bool(w["observed"]) else float(w["speed"]) for w in window
            ]
            try:
                res = self.engine.predict_multiple(sid, local_timestamps, speeds)
            except PredictionInputError as exc:
                logger.debug("Skipping forecast for sensor=%s at %s: %s", sid, as_of_utc, exc.message)
                continue

            for fc in res["forecasts"]:
                h_min = int(fc["horizon_minutes"])
                fc_utc, _ = local_naive_to_utc(str(fc["forecast_timestamp"]), source_timezone)
                interval = fc.get("prediction_interval") or {}
                cong = fc["congestion"]
                to_insert.append(
                    {
                        "mode": mode,
                        "source": source,
                        "sensor_id": sid,
                        "as_of_utc": as_of_utc,
                        "forecast_timestamp_utc": fc_utc,
                        "source_timezone": source_timezone,
                        "horizon_minutes": h_min,
                        "predicted_speed": float(fc["predicted_speed"]),
                        "unit": unit,
                        "congestion_category": cong.get("category"),
                        "congestion_basis": str(cong["basis"]),
                        "threshold_version": str(cong["threshold_version"]),
                        "model_name": str(fc["model_name"]),
                        "model_version": str(fc["model_version"]),
                        "artifact_sha256": model_hashes.get(h_min, ""),
                        "imputed_fraction": float(fc["imputed_fraction"]),
                        "warnings": list(fc.get("warnings", [])),
                        "interval_lower": interval.get("lower"),
                        "interval_upper": interval.get("upper"),
                        "interval_nominal_level": interval.get("nominal_level"),
                        "interval_val_coverage": interval.get("measured_validation_coverage"),
                    }
                )

        return self.repo.insert_forecasts(to_insert)
