# Phase 8 — Stage 2 Continuous Forecasting

## Flow
1. `ContinuousForecaster` (`src/forecasting/continuous_forecasting.py`) verifies the source is `compatible` in `data_sources` AND listed in `forecast_enabled_for_sources` (otherwise raises `CompatibilityRefusedError`).
2. Checks freshness against the **virtual clock** in replay mode (`freshness_threshold_minutes = 15`).
3. Retrieves the latest `13` observations (`window_length = 13`) ending at `as_of_utc` and verifies strict 5-minute grid alignment (`_is_grid_aligned`).
4. Calls the existing Phase 6 `PredictionEngine.predict_multiple()` directly (never copied) for all `207` sensors.
5. Stores forecasts via `INSERT OR IGNORE` with `model_name`, `model_version`, `artifact_sha256`, `congestion_category`, `congestion_basis`, `threshold_version`, `imputed_fraction`, `warnings`, and 90% conformal interval metadata.

## Offline Parity Check (Sensor `773869`, Validation Index `12`)
Compared stored SQLite forecast against direct `PredictionEngine.get_validation_replay("773869", 12)`:

| Horizon | Offline Prediction | Stored SQLite Forecast | Absolute Diff | Artifact SHA-256 Prefix |
| :--- | :--- | :--- | :--- | :--- |
| `+15m` | `64.060000` | `64.060000` | **`0.00e+00`** | `514e48e028ec…` |
| `+30m` | `62.650000` | `62.650000` | **`0.00e+00`** | `94d59bebd986…` |
| `+60m` | `62.310000` | `62.310000` | **`0.00e+00`** | `577ade688372…` |
