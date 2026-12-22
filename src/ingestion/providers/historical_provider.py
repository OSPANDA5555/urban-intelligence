"""Historical provider reading already-stored observations from SQLite."""

from __future__ import annotations

from typing import Any

from src.ingestion.providers.base import TrafficProvider
from src.storage.repositories import TrafficRepository


class HistoricalProvider(TrafficProvider):
    """Read-only provider exposing stored historical observations by mode and source."""

    def __init__(
        self,
        repo: TrafficRepository,
        source_name: str = "metr-la-val-replay",
        mode: str = "historical",
        source_timezone: str = "America/Los_Angeles",
        native_unit: str = "speed_units_unverified",
    ) -> None:
        self.repo = repo
        self.mode = mode
        self.source_name = source_name
        self.source_timezone = source_timezone
        self.native_unit = native_unit
        self.normalized_unit = native_unit
        self.semantics = "loop_detector_5min_speed"
        self.geography = "los_angeles_metr_la"
        self.sampling_interval_minutes = 5
        self.license_status = "unclear"

    def source_metadata(self) -> dict[str, Any]:
        return {
            "source_name": self.source_name,
            "mode": self.mode,
            "semantics": self.semantics,
            "geography": self.geography,
            "sampling_interval_minutes": self.sampling_interval_minutes,
            "source_timezone": self.source_timezone,
            "native_unit": self.native_unit,
            "normalized_unit": self.normalized_unit,
            "license_status": self.license_status,
            "retention_days": 365,
        }

    def fetch_sensor_metadata(self) -> list[dict[str, Any]]:
        return self.repo.list_sensors(self.source_name)

    def fetch_next_batch(
        self, cursor_index: int
    ) -> tuple[list[dict[str, Any]], int, str | None]:
        rows = self.repo.get_history(
            mode=self.mode, source=self.source_name, limit=207, offset=cursor_index
        )
        if not rows:
            return [], cursor_index, None
        return rows, cursor_index + len(rows), rows[-1]["timestamp_utc"]
