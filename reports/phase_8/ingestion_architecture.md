# Phase 8 — Stage 2 Ingestion Architecture

## Components
- **Config (`configs/ingestion.yaml`):** Parameters only (mode, source name, timezone `America/Los_Angeles`, units, compatibility-gate expectations, freshness/grid tolerances, retention, lease TTL, API pagination/date caps). All paths live in `configs/config.yaml`.
- **Validation & Safety (`src/ingestion/validation.py`):**
  - `redact_secrets_in_url()` — redacts query-string secrets (`key`, `token`, `secret`, `password`, `apikey`, `auth`) before logging.
  - `local_naive_to_utc()` / `utc_to_local_naive()` — `zoneinfo.ZoneInfo("America/Los_Angeles")` DST-aware conversion, tested across `2012-03-11` spring-forward (`01:55 PST → 09:55Z`, `03:00 PDT → 10:00Z`).
  - `convert_speed()` — exact unit conversion (`mph ↔ km/h`, `m/s ↔ km/h/mph`).
  - `bin_to_sampling_grid()` — snaps jittery timestamps to the 5-min grid within `60s` tolerance.
  - `validate_observation_speed()` — converts `None`/`0`/negative to `null` + `observed=False` (never passed through silently), rejects non-numeric/non-finite readings, flags out-of-range readings as `implausible_range`.
  - `check_compatibility_gate()` — enforces all 4 criteria strictly; failures downgrade the source to `observations_only`.
- **Providers (`src/ingestion/providers/`):**
  - `base.py` — shared `TrafficProvider` interface.
  - `replay_provider.py` — **validation split only** (`targets_raw_val.npy`, `observed_mask_val.npy`); structurally impossible to read or expose the test split. Loads verified `207/207` LA coordinates from `graph_sensor_locations.csv` (plain CSV, no pickle).
  - `historical_provider.py` — read-only query wrapper over stored SQLite observations.
- **Pipeline (`src/ingestion/ingestion_pipeline.py`):** Fetches from persisted watermark, validates, stores **unmodified raw observations** (no imputation written back), updates watermark.
- **Worker CLI (`src/ingestion/run.py`):** Runs as a separate process (`python -m src.ingestion.run --steps N`), acquires a SQLite job lease (`job_leases`) to prevent overlapping workers, handles `SIGINT`/`SIGTERM` gracefully, and logs run status in `ingestion_runs`.

## End-to-End 2-Stage Restart Recovery Proof
Ran `.venv/bin/python -m src.ingestion.run --steps 15` twice sequentially:
- Total stored observations: `6,210` (`30 × 207`), `30` distinct UTC timestamps, **`0` duplicates**, **`0` gaps**.
- Persisted watermark after restart: `cursor_index = 30`, `last_timestamp_utc = 2012-05-23T16:35:00Z`.
- Total forecasts created across both runs: `11,007`.
