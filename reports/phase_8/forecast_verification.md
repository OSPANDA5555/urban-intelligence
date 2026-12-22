# Phase 8 — Stage 2 Forecast Verification

## Method
`compute_forecast_verification()` (`src/analytics/forecast_verification.py`) performs an `INNER JOIN` between `forecasts` and `observations` on `(mode, source, segment_id, forecast_timestamp_utc)`, strictly filtering to **observed targets only** (`o.observed = 1 AND o.speed IS NOT NULL`). Exposed via `GET /api/v1/traffic/verification`.

## Realized Verification Results (First 30 Validation Replay Steps)
- **Mode / Source:** `replay` / `metr-la-val-replay` (`speed units (unverified)`)
- **Pairs evaluated:** `5,000` observed target pairs (query cap `limit=5000`, observed targets only)

| Horizon | `n_verified` | MAE | RMSE | Mean Bias (`pred - actual`) |
| :--- | :--- | :--- | :--- | :--- |
| `+15m` | `1,828` | `4.8061` | `7.9736` | `+0.6239` |
| `+30m` | `1,954` | `6.3050` | `9.8373` | `+1.3319` |
| `+60m` | `1,218` | `7.9593` | `12.1326` | `+2.5112` |

> **Caveat:** These numbers reflect only the first 30 replayed validation timestamps (afternoon `2012-05-23`), not the full validation split reported in Phase 5.
