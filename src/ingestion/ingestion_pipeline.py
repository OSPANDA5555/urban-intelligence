"""Ingestion pipeline: validate, normalize, store unmodified raw observations, update watermark."""

from __future__ import annotations

import logging
from typing import Any

from src.ingestion.providers.base import TrafficProvider
from src.ingestion.validation import (
    CompatibilityResult,
    check_compatibility_gate,
    convert_speed,
    validate_observation_speed,
)
from src.storage.repositories import TrafficRepository

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Runs one or more ingestion steps for any TrafficProvider."""

    def __init__(
        self,
        repo: TrafficRepository,
        provider: TrafficProvider,
        valid_training_sensors: set[str],
        ingestion_cfg: dict[str, Any],
    ) -> None:
        self.repo = repo
        self.provider = provider
        self.valid_training_sensors = valid_training_sensors
        self.cfg = ingestion_cfg
        self.ing_cfg = ingestion_cfg["ingestion"]
        self.gate_cfg = ingestion_cfg["compatibility_gate"]

    def initialize_metadata(self) -> CompatibilityResult:
        """Persist sensor metadata and compatibility-gate evaluation for this source."""
        sensors = self.provider.fetch_sensor_metadata()
        sensor_id_set = {str(s["sensor_id"]) for s in sensors}
        meta = self.provider.source_metadata()
        gate = check_compatibility_gate(
            source_meta=meta,
            valid_training_sensors=self.valid_training_sensors,
            source_sensors=sensor_id_set,
            expected_interval_minutes=int(self.gate_cfg["expected_sampling_interval_minutes"]),
            expected_geography=str(self.gate_cfg["expected_geography"]),
            expected_semantics=str(self.gate_cfg["expected_semantics"]),
        )
        self.repo.upsert_data_source(
            {
                **meta,
                "compatibility_status": "compatible" if gate.compatible else "observations_only",
                "compatibility_reason": gate.reason,
            }
        )
        if sensors:
            self.repo.upsert_sensors(sensors)
        return gate

    def ingest_one_step(self) -> dict[str, Any]:
        """Fetch next batch from persisted watermark, validate, store raw rows, advance watermark."""
        wm = self.repo.get_watermark(self.provider.mode, self.provider.source_name)
        cursor_idx = int(wm["cursor_index"])
        raw_obs, next_cursor, virtual_clock_utc = self.provider.fetch_next_batch(cursor_idx)
        if not raw_obs:
            return {
                "fetched": 0,
                "stored": 0,
                "rejected": 0,
                "cursor_index": cursor_idx,
                "next_cursor": next_cursor,
                "virtual_clock_utc": virtual_clock_utc,
                "sensor_ids": [],
            }

        allow_zero = bool(self.ing_cfg.get("allow_zero_or_negative_speeds", False))
        min_p = float(self.cfg["anomaly_detection"]["min_plausible_speed"])
        max_p = float(self.cfg["anomaly_detection"]["max_plausible_speed"])
        target_unit = str(self.cfg["mode"]["normalized_unit"])

        normalized_rows: list[dict[str, Any]] = []
        rejected = 0
        for item in raw_obs:
            sid = str(item.get("segment_id", "")).strip()
            if not sid:
                rejected += 1
                continue
            raw_speed = item.get("speed")
            speed_val, observed, quality = validate_observation_speed(
                raw_speed,
                allow_zero_or_negative=allow_zero,
                min_plausible=min_p,
                max_plausible=max_p,
            )
            try:
                converted = convert_speed(speed_val, self.provider.native_unit, target_unit)
            except ValueError:
                converted = speed_val
            normalized_rows.append(
                {
                    "mode": self.provider.mode,
                    "source": self.provider.source_name,
                    "segment_id": sid,
                    "timestamp_utc": item["timestamp_utc"],
                    "local_timestamp": item["local_timestamp"],
                    "source_timezone": self.provider.source_timezone,
                    # Raw observation stored UNMODIFIED (never imputed here).
                    "speed": converted,
                    "observed": observed,
                    "native_unit": self.provider.native_unit,
                    "normalized_unit": target_unit,
                    "quality_status": quality,
                    "latitude": item.get("latitude"),
                    "longitude": item.get("longitude"),
                }
            )

        stored = self.repo.upsert_observations(normalized_rows)
        self.repo.set_watermark(
            self.provider.mode, self.provider.source_name, next_cursor, virtual_clock_utc
        )
        return {
            "fetched": len(raw_obs),
            "stored": stored,
            "rejected": rejected,
            "cursor_index": cursor_idx,
            "next_cursor": next_cursor,
            "virtual_clock_utc": virtual_clock_utc,
            "sensor_ids": [r["segment_id"] for r in normalized_rows],
        }
