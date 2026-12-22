# Phase 8 — Stage 2 Database Design

## Engine & Safety
- **SQLite** (local laptop-friendly, zero external infrastructure) in **WAL mode** (`PRAGMA journal_mode = WAL`, `PRAGMA foreign_keys = ON`, `PRAGMA busy_timeout = 10000`).
- Database file path comes from `configs/config.yaml` (`data/ingestion/urban_intelligence.db`) and is gitignored (`data/ingestion/`, `*.db*`).
- All SQL lives inside `src/storage/repositories.py` using **parameterized queries only** (verified harmless against SQL-injection input in `test_mode_isolation_sql_injection_and_retention_purge`).
- Schema version tracked in `schema_version` (`version = 1`).

## Tables & Key Constraints
| Table | Purpose | Unique / Primary Key |
| :--- | :--- | :--- |
| `schema_version` | Schema tracking | `PRIMARY KEY (version)` |
| `data_sources` | Source metadata, compatibility gate outcome, retention | `PRIMARY KEY (source_name)` |
| `sensors` | Verified sensor IDs, LA coordinates, license status | `PRIMARY KEY (sensor_id)` |
| `observations` | Raw unmodified observations (`mode`, `source`, UTC + local timestamp, `speed`, `observed`, units, `quality_status`) | `UNIQUE (mode, source, segment_id, timestamp_utc)` |
| `model_versions` | Registered model versions & SHA-256 digests | `PRIMARY KEY (model_name, model_version, horizon_minutes)` |
| `forecasts` | Generated forecasts with `artifact_sha256`, congestion category/basis, conformal interval | `UNIQUE (mode, source, model_version, sensor_id, as_of_utc, horizon_minutes)` |
| `anomalies` | Traffic & sensor-quality anomalies (Stage 3) | `UNIQUE (mode, source, sensor_id, anomaly_type, start_utc)` |
| `ingestion_runs` | Worker run history, counts, virtual clock, errors | `PRIMARY KEY (id)` |
| `watermarks` | Crash-safe replay cursor per `(mode, source)` | `PRIMARY KEY (mode, source)` |
| `job_leases` | Non-overlapping worker lock with TTL | `PRIMARY KEY (job_name)` |

## Mode Isolation & Retention
- Every query filters explicitly by `(mode, source)`. Replay rows and live rows never mix.
- `purge_older_than(mode, source, cutoff_utc)` deletes expired observations, forecasts, and anomalies and is covered by unit test.
