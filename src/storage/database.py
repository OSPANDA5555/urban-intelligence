"""SQLite database initialization (WAL mode, schema versioning, short transactions)."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY,
    applied_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS data_sources (
    source_name TEXT PRIMARY KEY,
    mode TEXT NOT NULL,
    semantics TEXT NOT NULL,
    geography TEXT NOT NULL,
    sampling_interval_minutes INTEGER NOT NULL,
    source_timezone TEXT NOT NULL,
    native_unit TEXT NOT NULL,
    normalized_unit TEXT NOT NULL,
    compatibility_status TEXT NOT NULL,
    compatibility_reason TEXT NOT NULL,
    license_status TEXT NOT NULL,
    retention_days INTEGER NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sensors (
    sensor_id TEXT PRIMARY KEY,
    source_name TEXT NOT NULL,
    latitude REAL,
    longitude REAL,
    coord_verified INTEGER NOT NULL DEFAULT 0,
    coord_license_status TEXT NOT NULL DEFAULT 'unclear',
    in_training_set INTEGER NOT NULL DEFAULT 0,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mode TEXT NOT NULL,
    source TEXT NOT NULL,
    segment_id TEXT NOT NULL,
    timestamp_utc TEXT NOT NULL,
    local_timestamp TEXT NOT NULL,
    source_timezone TEXT NOT NULL,
    speed REAL,
    observed INTEGER NOT NULL,
    native_unit TEXT NOT NULL,
    normalized_unit TEXT NOT NULL,
    quality_status TEXT NOT NULL,
    latitude REAL,
    longitude REAL,
    ingested_at_utc TEXT NOT NULL,
    UNIQUE (mode, source, segment_id, timestamp_utc)
);

CREATE INDEX IF NOT EXISTS idx_obs_mode_source_ts
    ON observations (mode, source, timestamp_utc);
CREATE INDEX IF NOT EXISTS idx_obs_sensor_ts
    ON observations (mode, source, segment_id, timestamp_utc);

CREATE TABLE IF NOT EXISTS model_versions (
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    horizon_minutes INTEGER NOT NULL,
    artifact_sha256 TEXT NOT NULL,
    registered_at_utc TEXT NOT NULL,
    PRIMARY KEY (model_name, model_version, horizon_minutes)
);

CREATE TABLE IF NOT EXISTS forecasts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mode TEXT NOT NULL,
    source TEXT NOT NULL,
    sensor_id TEXT NOT NULL,
    as_of_utc TEXT NOT NULL,
    forecast_timestamp_utc TEXT NOT NULL,
    source_timezone TEXT NOT NULL,
    horizon_minutes INTEGER NOT NULL,
    predicted_speed REAL NOT NULL,
    unit TEXT NOT NULL,
    congestion_category TEXT,
    congestion_basis TEXT NOT NULL,
    threshold_version TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    artifact_sha256 TEXT NOT NULL,
    imputed_fraction REAL NOT NULL,
    warnings_json TEXT NOT NULL,
    interval_lower REAL,
    interval_upper REAL,
    interval_nominal_level TEXT,
    interval_val_coverage REAL,
    created_at_utc TEXT NOT NULL,
    UNIQUE (mode, source, model_version, sensor_id, as_of_utc, horizon_minutes)
);

CREATE INDEX IF NOT EXISTS idx_fc_mode_source_asof
    ON forecasts (mode, source, as_of_utc);
CREATE INDEX IF NOT EXISTS idx_fc_target_lookup
    ON forecasts (mode, source, sensor_id, forecast_timestamp_utc);

CREATE TABLE IF NOT EXISTS anomalies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mode TEXT NOT NULL,
    source TEXT NOT NULL,
    sensor_id TEXT NOT NULL,
    anomaly_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    message TEXT NOT NULL,
    start_utc TEXT NOT NULL,
    end_utc TEXT NOT NULL,
    observed_speed REAL,
    baseline_speed REAL,
    score REAL,
    supporting_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    UNIQUE (mode, source, sensor_id, anomaly_type, start_utc)
);

CREATE INDEX IF NOT EXISTS idx_anom_mode_source_start
    ON anomalies (mode, source, start_utc);

CREATE TABLE IF NOT EXISTS ingestion_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mode TEXT NOT NULL,
    source TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at_utc TEXT NOT NULL,
    finished_at_utc TEXT,
    records_fetched INTEGER NOT NULL DEFAULT 0,
    records_stored INTEGER NOT NULL DEFAULT 0,
    records_rejected INTEGER NOT NULL DEFAULT 0,
    forecasts_created INTEGER NOT NULL DEFAULT 0,
    virtual_clock_utc TEXT,
    error_message TEXT
);

CREATE TABLE IF NOT EXISTS watermarks (
    mode TEXT NOT NULL,
    source TEXT NOT NULL,
    cursor_index INTEGER NOT NULL DEFAULT 0,
    last_timestamp_utc TEXT,
    updated_at_utc TEXT NOT NULL,
    PRIMARY KEY (mode, source)
);

CREATE TABLE IF NOT EXISTS job_leases (
    job_name TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    acquired_at_utc TEXT NOT NULL,
    expires_at_utc TEXT NOT NULL
);
"""


class Database:
    """Thread-safe lightweight SQLite wrapper with WAL mode and schema init."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 10000;")
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc).isoformat()
        with self.transaction() as conn:
            conn.executescript(SCHEMA_SQL)
            cur = conn.execute(
                "SELECT version FROM schema_version WHERE version = ?", (SCHEMA_VERSION,)
            )
            if cur.fetchone() is None:
                conn.execute(
                    "INSERT INTO schema_version (version, applied_at_utc) VALUES (?, ?)",
                    (SCHEMA_VERSION, now),
                )
