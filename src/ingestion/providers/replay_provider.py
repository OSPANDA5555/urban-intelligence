"""METR-LA validation-split replay provider.

STRUCTURAL SAFETY GUARANTEE:
This provider ONLY loads `targets_raw_val.npy` and `observed_mask_val.npy` using
the validation slice `[val.start_index, val.end_index_exclusive)` from
`manifest.json`. It NEVER loads or exposes the test split.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.ingestion.providers.base import TrafficProvider
from src.ingestion.validation import local_naive_to_utc
from src.utils.config import get_project_paths, load_config

LA_BBOX = (33.7, 34.4, -118.7, -118.1)


class MetrLaReplayProvider(TrafficProvider):
    """Replays METR-LA validation-split timestamps in strict chronological order."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        source_name: str = "metr-la-val-replay",
        source_timezone: str = "America/Los_Angeles",
        native_unit: str = "speed_units_unverified",
        retention_days: int = 365,
    ) -> None:
        self.mode = "replay"
        self.source_name = source_name
        self.source_timezone = source_timezone
        self.native_unit = native_unit
        self.normalized_unit = native_unit
        self.semantics = "loop_detector_5min_speed"
        self.geography = "los_angeles_metr_la"
        self.sampling_interval_minutes = 5
        self.license_status = "unclear"
        self.retention_days = retention_days

        cfg = load_config(config_path)
        paths = get_project_paths(cfg)
        self.processed_dir = paths["processed_dir"] / "metr-la"
        self.sensor_graph_dir = paths["sensor_graph_dir"]

        manifest = json.loads((self.processed_dir / "manifest.json").read_text(encoding="utf-8"))
        val_meta = manifest["splits"]["val"]
        # Explicitly lock to validation split only; never touch test split.
        self._val_start = int(val_meta["start_index"])
        self._val_end = int(val_meta["end_index_exclusive"])
        self._split_name = "val"

        self.sensor_ids: list[str] = json.loads(
            (self.processed_dir / "sensor_ids.json").read_text(encoding="utf-8")
        )
        all_ts = np.load(self.processed_dir / "timestamps.npy", allow_pickle=False)
        self.timestamps: np.ndarray = all_ts[self._val_start : self._val_end]
        self.targets: np.ndarray = np.load(
            self.processed_dir / "targets_raw_val.npy", allow_pickle=False
        )
        self.observed_mask: np.ndarray = np.load(
            self.processed_dir / "observed_mask_val.npy", allow_pickle=False
        ).astype(bool)

        if len(self.timestamps) != self.targets.shape[0]:
            raise ValueError("Validation timestamps and targets length mismatch.")
        self.total_steps = int(self.targets.shape[0])
        self.coords_by_id = self._load_verified_coordinates()

    def _load_verified_coordinates(self) -> dict[str, tuple[float, float]]:
        csv_path = self.sensor_graph_dir / "graph_sensor_locations.csv"
        if not csv_path.exists():
            return {}
        coords: dict[str, tuple[float, float]] = {}
        with csv_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                sid = str(row["sensor_id"]).strip()
                lat = float(row["latitude"])
                lon = float(row["longitude"])
                if LA_BBOX[0] <= lat <= LA_BBOX[1] and LA_BBOX[2] <= lon <= LA_BBOX[3]:
                    coords[sid] = (lat, lon)
        return coords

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
            "retention_days": self.retention_days,
        }

    def fetch_sensor_metadata(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for sid in self.sensor_ids:
            coord = self.coords_by_id.get(sid)
            out.append(
                {
                    "sensor_id": sid,
                    "source_name": self.source_name,
                    "latitude": coord[0] if coord else None,
                    "longitude": coord[1] if coord else None,
                    "coord_verified": coord is not None,
                    "coord_license_status": "unclear",
                    "in_training_set": True,
                }
            )
        return out

    def fetch_next_batch(
        self, cursor_index: int
    ) -> tuple[list[dict[str, Any]], int, str | None]:
        """Fetch all 207 sensors for one validation timestamp step."""
        if cursor_index < 0 or cursor_index >= self.total_steps:
            return [], cursor_index, None
        local_raw = str(self.timestamps[cursor_index])
        ts_utc, local_norm = local_naive_to_utc(local_raw, self.source_timezone)
        row_speeds = self.targets[cursor_index]
        row_obs = self.observed_mask[cursor_index]
        raw_obs: list[dict[str, Any]] = []
        for col_idx, sid in enumerate(self.sensor_ids):
            coord = self.coords_by_id.get(sid)
            raw_val = None if not bool(row_obs[col_idx]) else float(row_speeds[col_idx])
            raw_obs.append(
                {
                    "segment_id": sid,
                    "timestamp_utc": ts_utc,
                    "local_timestamp": local_norm,
                    "speed": raw_val,
                    "latitude": coord[0] if coord else None,
                    "longitude": coord[1] if coord else None,
                }
            )
        return raw_obs, cursor_index + 1, ts_utc
