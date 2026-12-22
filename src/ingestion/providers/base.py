"""Shared provider interface for historical, replay, and future live traffic providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class TrafficProvider(ABC):
    """Minimal contract shared across operating modes."""

    mode: str
    source_name: str
    source_timezone: str
    native_unit: str
    semantics: str
    geography: str
    sampling_interval_minutes: int
    license_status: str

    @abstractmethod
    def source_metadata(self) -> dict[str, Any]:
        """Return metadata for the data_sources table and compatibility gate."""

    @abstractmethod
    def fetch_sensor_metadata(self) -> list[dict[str, Any]]:
        """Return verified sensor/segment metadata rows."""

    @abstractmethod
    def fetch_next_batch(self, cursor_index: int) -> tuple[list[dict[str, Any]], int, str | None]:
        """Return (raw_observations, next_cursor_index, virtual_clock_utc_or_none)."""
