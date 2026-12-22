"""Repository layer for parameterized SQLite access (strict mode filtering)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

from src.storage.database import Database


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TrafficRepository:
    """All SQL access lives here; strictly parameterized, always mode-scoped."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def upsert_data_source(self, record: dict[str, Any]) -> None:
        sql = """
        INSERT INTO data_sources (
            source_name, mode, semantics, geography, sampling_interval_minutes,
            source_timezone, native_unit, normalized_unit, compatibility_status,
            compatibility_reason, license_status, retention_days, updated_at_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(source_name) DO UPDATE SET
            mode=excluded.mode,
            semantics=excluded.semantics,
            geography=excluded.geography,
            sampling_interval_minutes=excluded.sampling_interval_minutes,
            source_timezone=excluded.source_timezone,
            native_unit=excluded.native_unit,
            normalized_unit=excluded.normalized_unit,
            compatibility_status=excluded.compatibility_status,
            compatibility_reason=excluded.compatibility_reason,
            license_status=excluded.license_status,
            retention_days=excluded.retention_days,
            updated_at_utc=excluded.updated_at_utc
        """
        with self.db.transaction() as conn:
            conn.execute(
                sql,
                (
                    record["source_name"],
                    record["mode"],
                    record["semantics"],
                    record["geography"],
                    int(record["sampling_interval_minutes"]),
                    record["source_timezone"],
                    record["native_unit"],
                    record["normalized_unit"],
                    record["compatibility_status"],
                    record["compatibility_reason"],
                    record["license_status"],
                    int(record["retention_days"]),
                    utc_now_iso(),
                ),
            )

    def get_data_source(self, source_name: str) -> dict[str, Any] | None:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM data_sources WHERE source_name = ?", (source_name,)
            ).fetchone()
            return dict(row) if row else None

    def upsert_sensors(self, sensors: list[dict[str, Any]]) -> None:
        sql = """
        INSERT INTO sensors (
            sensor_id, source_name, latitude, longitude, coord_verified,
            coord_license_status, in_training_set, updated_at_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(sensor_id) DO UPDATE SET
            source_name=excluded.source_name,
            latitude=excluded.latitude,
            longitude=excluded.longitude,
            coord_verified=excluded.coord_verified,
            coord_license_status=excluded.coord_license_status,
            in_training_set=excluded.in_training_set,
            updated_at_utc=excluded.updated_at_utc
        """
        now = utc_now_iso()
        rows = [
            (
                str(s["sensor_id"]),
                s["source_name"],
                s.get("latitude"),
                s.get("longitude"),
                1 if s.get("coord_verified") else 0,
                s.get("coord_license_status", "unclear"),
                1 if s.get("in_training_set") else 0,
                now,
            )
            for s in sensors
        ]
        with self.db.transaction() as conn:
            conn.executemany(sql, rows)

    def list_sensors(self, source_name: str | None = None) -> list[dict[str, Any]]:
        with self.db.transaction() as conn:
            if source_name:
                rows = conn.execute(
                    "SELECT * FROM sensors WHERE source_name = ? ORDER BY sensor_id",
                    (source_name,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM sensors ORDER BY sensor_id").fetchall()
            return [dict(r) for r in rows]

    def upsert_observations(self, observations: list[dict[str, Any]]) -> int:
        if not observations:
            return 0
        sql = """
        INSERT INTO observations (
            mode, source, segment_id, timestamp_utc, local_timestamp,
            source_timezone, speed, observed, native_unit, normalized_unit,
            quality_status, latitude, longitude, ingested_at_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(mode, source, segment_id, timestamp_utc) DO UPDATE SET
            speed=excluded.speed,
            observed=excluded.observed,
            quality_status=excluded.quality_status,
            ingested_at_utc=excluded.ingested_at_utc
        """
        now = utc_now_iso()
        rows = [
            (
                o["mode"],
                o["source"],
                str(o["segment_id"]),
                o["timestamp_utc"],
                o["local_timestamp"],
                o["source_timezone"],
                o["speed"],
                1 if o["observed"] else 0,
                o["native_unit"],
                o["normalized_unit"],
                o["quality_status"],
                o.get("latitude"),
                o.get("longitude"),
                now,
            )
            for o in observations
        ]
        with self.db.transaction() as conn:
            conn.executemany(sql, rows)
        return len(rows)

    def get_latest_observations(
        self, mode: str, source: str, limit: int = 207
    ) -> list[dict[str, Any]]:
        with self.db.transaction() as conn:
            latest_row = conn.execute(
                """
                SELECT MAX(timestamp_utc) AS max_ts
                FROM observations
                WHERE mode = ? AND source = ?
                """,
                (mode, source),
            ).fetchone()
            max_ts = latest_row["max_ts"] if latest_row else None
            if not max_ts:
                return []
            rows = conn.execute(
                """
                SELECT * FROM observations
                WHERE mode = ? AND source = ? AND timestamp_utc = ?
                ORDER BY segment_id
                LIMIT ?
                """,
                (mode, source, max_ts, int(limit)),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_history(
        self,
        mode: str,
        source: str,
        sensor_id: str | None = None,
        start_utc: str | None = None,
        end_utc: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        clauses = ["mode = ?", "source = ?"]
        params: list[Any] = [mode, source]
        if sensor_id is not None:
            clauses.append("segment_id = ?")
            params.append(sensor_id)
        if start_utc is not None:
            clauses.append("timestamp_utc >= ?")
            params.append(start_utc)
        if end_utc is not None:
            clauses.append("timestamp_utc <= ?")
            params.append(end_utc)
        where_sql = " AND ".join(clauses)
        params.extend([int(limit), int(offset)])
        with self.db.transaction() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM observations
                WHERE {where_sql}
                ORDER BY timestamp_utc ASC, segment_id ASC
                LIMIT ? OFFSET ?
                """,
                tuple(params),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_recent_window(
        self,
        mode: str,
        source: str,
        sensor_id: str,
        as_of_utc: str,
        window_length: int,
    ) -> list[dict[str, Any]]:
        """Return up to window_length observations ending at or before as_of_utc, oldest first."""
        with self.db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM observations
                WHERE mode = ? AND source = ? AND segment_id = ? AND timestamp_utc <= ?
                ORDER BY timestamp_utc DESC
                LIMIT ?
                """,
                (mode, source, sensor_id, as_of_utc, int(window_length)),
            ).fetchall()
            return [dict(r) for r in reversed(rows)]

    def register_model_version(
        self, model_name: str, model_version: str, horizon_minutes: int, artifact_sha256: str
    ) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO model_versions (
                    model_name, model_version, horizon_minutes, artifact_sha256, registered_at_utc
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(model_name, model_version, horizon_minutes) DO UPDATE SET
                    artifact_sha256=excluded.artifact_sha256,
                    registered_at_utc=excluded.registered_at_utc
                """,
                (model_name, model_version, int(horizon_minutes), artifact_sha256, utc_now_iso()),
            )

    def insert_forecasts(self, forecasts: list[dict[str, Any]]) -> int:
        if not forecasts:
            return 0
        sql = """
        INSERT OR IGNORE INTO forecasts (
            mode, source, sensor_id, as_of_utc, forecast_timestamp_utc,
            source_timezone, horizon_minutes, predicted_speed, unit,
            congestion_category, congestion_basis, threshold_version,
            model_name, model_version, artifact_sha256, imputed_fraction,
            warnings_json, interval_lower, interval_upper,
            interval_nominal_level, interval_val_coverage, created_at_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        now = utc_now_iso()
        inserted = 0
        with self.db.transaction() as conn:
            for f in forecasts:
                cur = conn.execute(
                    sql,
                    (
                        f["mode"],
                        f["source"],
                        str(f["sensor_id"]),
                        f["as_of_utc"],
                        f["forecast_timestamp_utc"],
                        f["source_timezone"],
                        int(f["horizon_minutes"]),
                        float(f["predicted_speed"]),
                        f["unit"],
                        f.get("congestion_category"),
                        f["congestion_basis"],
                        f["threshold_version"],
                        f["model_name"],
                        f["model_version"],
                        f["artifact_sha256"],
                        float(f["imputed_fraction"]),
                        json.dumps(f.get("warnings", [])),
                        f.get("interval_lower"),
                        f.get("interval_upper"),
                        f.get("interval_nominal_level"),
                        f.get("interval_val_coverage"),
                        now,
                    ),
                )
                inserted += cur.rowcount
        return inserted

    def get_forecasts(
        self,
        mode: str,
        source: str,
        sensor_id: str | None = None,
        horizon_minutes: int | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses = ["mode = ?", "source = ?"]
        params: list[Any] = [mode, source]
        if sensor_id is not None:
            clauses.append("sensor_id = ?")
            params.append(sensor_id)
        if horizon_minutes is not None:
            clauses.append("horizon_minutes = ?")
            params.append(int(horizon_minutes))
        where_sql = " AND ".join(clauses)
        params.append(int(limit))
        with self.db.transaction() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM forecasts
                WHERE {where_sql}
                ORDER BY as_of_utc DESC, sensor_id ASC, horizon_minutes ASC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["warnings"] = json.loads(d.pop("warnings_json"))
                out.append(d)
            return out

    def insert_anomalies(self, anomalies: list[dict[str, Any]]) -> int:
        if not anomalies:
            return 0
        sql = """
        INSERT OR IGNORE INTO anomalies (
            mode, source, sensor_id, anomaly_type, severity, message,
            start_utc, end_utc, observed_speed, baseline_speed, score,
            supporting_json, created_at_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        now = utc_now_iso()
        inserted = 0
        with self.db.transaction() as conn:
            for a in anomalies:
                cur = conn.execute(
                    sql,
                    (
                        a["mode"],
                        a["source"],
                        str(a["sensor_id"]),
                        a["anomaly_type"],
                        a["severity"],
                        a["message"],
                        a["start_utc"],
                        a["end_utc"],
                        a.get("observed_speed"),
                        a.get("baseline_speed"),
                        a.get("score"),
                        json.dumps(a.get("supporting", {})),
                        now,
                    ),
                )
                inserted += cur.rowcount
        return inserted

    def get_anomalies(
        self,
        mode: str,
        source: str,
        anomaly_type: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses = ["mode = ?", "source = ?"]
        params: list[Any] = [mode, source]
        if anomaly_type is not None:
            clauses.append("anomaly_type = ?")
            params.append(anomaly_type)
        where_sql = " AND ".join(clauses)
        params.append(int(limit))
        with self.db.transaction() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM anomalies
                WHERE {where_sql}
                ORDER BY start_utc DESC, sensor_id ASC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["supporting"] = json.loads(d.pop("supporting_json"))
                out.append(d)
            return out

    def get_watermark(self, mode: str, source: str) -> dict[str, Any]:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM watermarks WHERE mode = ? AND source = ?",
                (mode, source),
            ).fetchone()
            if row:
                return dict(row)
            return {"mode": mode, "source": source, "cursor_index": 0, "last_timestamp_utc": None}

    def set_watermark(
        self, mode: str, source: str, cursor_index: int, last_timestamp_utc: str | None
    ) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO watermarks (mode, source, cursor_index, last_timestamp_utc, updated_at_utc)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(mode, source) DO UPDATE SET
                    cursor_index=excluded.cursor_index,
                    last_timestamp_utc=excluded.last_timestamp_utc,
                    updated_at_utc=excluded.updated_at_utc
                """,
                (mode, source, int(cursor_index), last_timestamp_utc, utc_now_iso()),
            )

    def start_run(self, mode: str, source: str) -> int:
        with self.db.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO ingestion_runs (mode, source, status, started_at_utc)
                VALUES (?, ?, 'running', ?)
                """,
                (mode, source, utc_now_iso()),
            )
            return int(cur.lastrowid)

    def finish_run(
        self,
        run_id: int,
        status: str,
        records_fetched: int,
        records_stored: int,
        records_rejected: int,
        forecasts_created: int,
        virtual_clock_utc: str | None = None,
        error_message: str | None = None,
    ) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE ingestion_runs SET
                    status = ?,
                    finished_at_utc = ?,
                    records_fetched = ?,
                    records_stored = ?,
                    records_rejected = ?,
                    forecasts_created = ?,
                    virtual_clock_utc = ?,
                    error_message = ?
                WHERE id = ?
                """,
                (
                    status,
                    utc_now_iso(),
                    int(records_fetched),
                    int(records_stored),
                    int(records_rejected),
                    int(forecasts_created),
                    virtual_clock_utc,
                    error_message,
                    int(run_id),
                ),
            )

    def get_latest_run(self, mode: str, source: str) -> dict[str, Any] | None:
        with self.db.transaction() as conn:
            row = conn.execute(
                """
                SELECT * FROM ingestion_runs
                WHERE mode = ? AND source = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (mode, source),
            ).fetchone()
            return dict(row) if row else None

    def acquire_lease(self, job_name: str, owner_id: str, ttl_seconds: int = 120) -> bool:
        """Acquire a non-overlapping worker lease. Returns False if another active lease holds it."""
        now = datetime.now(timezone.utc)
        expires = now + timedelta(seconds=ttl_seconds)
        now_iso = now.isoformat()
        exp_iso = expires.isoformat()
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT owner_id, expires_at_utc FROM job_leases WHERE job_name = ?",
                (job_name,),
            ).fetchone()
            if row is not None:
                if row["owner_id"] != owner_id and row["expires_at_utc"] > now_iso:
                    return False
            conn.execute(
                """
                INSERT INTO job_leases (job_name, owner_id, acquired_at_utc, expires_at_utc)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(job_name) DO UPDATE SET
                    owner_id=excluded.owner_id,
                    acquired_at_utc=excluded.acquired_at_utc,
                    expires_at_utc=excluded.expires_at_utc
                """,
                (job_name, owner_id, now_iso, exp_iso),
            )
            return True

    def release_lease(self, job_name: str, owner_id: str) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                "DELETE FROM job_leases WHERE job_name = ? AND owner_id = ?",
                (job_name, owner_id),
            )

    def purge_older_than(
        self, mode: str, source: str, cutoff_utc: str
    ) -> dict[str, int]:
        """Delete observations, forecasts, and anomalies older than cutoff_utc."""
        with self.db.transaction() as conn:
            c1 = conn.execute(
                "DELETE FROM observations WHERE mode = ? AND source = ? AND timestamp_utc < ?",
                (mode, source, cutoff_utc),
            ).rowcount
            c2 = conn.execute(
                "DELETE FROM forecasts WHERE mode = ? AND source = ? AND as_of_utc < ?",
                (mode, source, cutoff_utc),
            ).rowcount
            c3 = conn.execute(
                "DELETE FROM anomalies WHERE mode = ? AND source = ? AND start_utc < ?",
                (mode, source, cutoff_utc),
            ).rowcount
        return {"observations": c1, "forecasts": c2, "anomalies": c3}
