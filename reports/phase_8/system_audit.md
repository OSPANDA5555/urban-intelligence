# Phase 8 — Stage 1 System Audit

**Date:** 2026-12-22  
**Commit audited:** `51c88aa` (`main`, clean working tree)

## 1. Repository & Artifact Verification
- **Git status:** Clean (`git status --short` empty). Latest commit: `51c88aa Phase 7: Interactive dashboard, API integration, tests, and reports`.
- **Processed METR-LA artifacts** (`data/processed/metr-la/`): Present and intact (`features_{train,val,test}.npy`, `targets_raw_*.npy`, `observed_mask_*.npy`, `imputed_mask_*.npy`, `outlier_mask_*.npy`, `timestamps.npy`, `sensor_ids.json`, `scaler.json`, `manifest.json`, `validation_report.json`).
- **Sensor graph files** (`data/raw/sensor_graph/`): Plain CSVs (`graph_sensor_locations.csv`, `distances_la_2012.csv`, `graph_sensor_ids.txt`), validated `adj_mx.npz` + `adj_mx.meta.json` (plus untouched legacy `.pkl` files).
- **Production manifest** (`configs/production_manifest.json`): Winner `xgboost_p5` (`phase5-opt-v1`) across horizons `15`, `30`, `60` min (`3`, `6`, `12` steps). Phase 5 frozen selection SHA-256: `6cfce491965bced867ada65973ff296b293f532b7696bf117e26974d400d277b`.
- **Global scaler** (`data/processed/metr-la/scaler.json`): `standard` global, `mean = 58.58425763745299`, `std = 12.822883201583679`.

## 2. Existing Test Suite Results (Raw Summary)
- **Phase 1–3, 5, 6 pytest:** `71 passed in 4.98s` (Python 3.11.16, pytest 9.2.0).
- **Phase 4 PyTorch pytest** (separate process due to macOS dual-`libomp`): `14 passed in 2.73s` (`tests/test_lstm_model.py` through `tests/test_reproducibility.py`).
- **Frontend Vitest + RTL (`npm test`):** `Test Files 3 passed (3), Tests 13 passed (13)` in `1.29s`.
- **Total verified tests:** `98 / 98` passing.

## 3. Phase 2 & Phase 6 Data Facts / Input Contract
- **Dataset:** `metr-la` (`34,272 × 207`, `2012-03-01T00:00:00` → `2012-06-27T23:55:00`).
- **Sampling interval:** `5` minutes (uniform, 0 timestamp gaps, 0 duplicate timestamps).
- **Measurement semantics:** Single numeric matrix per sensor (DCRNN README describes highway traffic speed; units are **not embedded** inside `metr-la.h5` — marked `speed units (unverified)` in Phase 7).
- **Missing-value encoding:** `0` NaNs in raw HDF5; `575,302` zeros (`8.1094%`) converted to `NaN` + boolean `observed_mask`. Causal forward-fill (`max_ffill_gap = 6` steps / 30 min) filled `88,433` values; `486,869` remain `NaN`.
- **Input contract (`configs/serving.yaml`):** `window_length = 13` steps (`[t-12, ..., t]`), `23` tabular features, `max_missing_fraction = 0.50`, `allow_zero_or_negative_speeds = false`, `max_batch_size = 64`.
- **Splits (`manifest.json`):** `train [0, 23990)`, `val [23990, 29131)`, `test [29131, 34272)` (chronological 70/15/15). **Replay mode will use `val` only; `test` is never replayed.**
- **Licensing:** DCRNN repository code is **MIT License**; METR-LA traffic data and sensor location CSV license status is **unclear**.

## 4. Empirical Dataset Timezone & DST Verification
Inspected `data/processed/metr-la/timestamps.npy` with `targets_raw_train.npy` and `observed_mask_train.npy` (observed values only):

- **US DST spring-forward date (`2012-03-11`, `America/Los_Angeles` 02:00 PST → 03:00 PDT):**
  - All 12 slots `2012-03-11T02:00:00` through `2012-03-11T02:55:00` exist in the uniform 5-min grid and have **`mean_observed_fraction = 0.0000`** (100% missing across all 207 sensors).
- **Weekday hourly mean speeds (train split, observed only):**
  - Lowest 3 hours: **`17:00` (`46.90`)**, **`16:00` (`49.24`)**, **`08:00` (`49.54`)**.
  - Highest 3 hours: `21:00` (`63.23`), `22:00` (`63.19`), `23:00` (`62.80`).
- **Pre-DST vs. Post-DST commute trough stability:**
  - Pre-DST (Mar 1–10): weekday AM trough = hour **`8`** (`49.06`), PM trough = hour **`17`** (`47.12`).
  - Post-DST (Mar 12–25): weekday AM trough = hour **`8`** (`49.00`), PM trough = hour **`17`** (`45.09`).
- **Conclusion:** Strong empirical evidence confirms the timezone-naive timestamps in `metr-la.h5` represent **local `America/Los_Angeles` wall-clock time** (PST `UTC-8` before `2012-03-11 02:00`, PDT `UTC-7` from `2012-03-11 03:00`). Stage 2 will store UTC + `source_timezone = "America/Los_Angeles"` and test conversion across the `2012-03-11` DST boundary.

## 5. Sensor Coordinate Metadata Verification
Inspected `data/raw/sensor_graph/graph_sensor_locations.csv` (plain CSV, no pickle):
- **Row count & uniqueness:** `207` rows, `207` unique `sensor_id`s.
- **Order match vs. `sensor_ids.json`:** Exact **207 / 207** match.
- **Coordinate range:** `latitude ∈ [34.04301, 34.22164]`, `longitude ∈ [-118.53680, -118.18290]`.
- **Los Angeles metro bounding box check (`[33.7, 34.4] × [-118.7, -118.1]`):** **207 / 207** inside box (`0` outliers).
- **Provenance & license:** Fetched from `https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/graph_sensor_locations.csv` (repo code MIT; underlying sensor coordinate data license **unclear**).

## 6. Known Pre-Existing Notes Carried Into Phase 8
- macOS dual-`libomp` deadlock requires running `xgboost` tests and `torch` tests in separate `pytest` processes (FastAPI server uses `xgboost_p5` only, no `torch`).
- Phase 7 `npm audit` noted 3 runtime advisories (`react-router-dom`, `zod`) and 8 dev-only advisories requiring breaking major upgrades.
- `POST /api/v1/predict/batch` max is `64` items; Phase 8 will provide a dedicated `GET /api/v1/traffic/congestion` endpoint backed by SQLite so full-network congestion distribution works honestly without hitting the batch cap.
