# Phase 8 — Performance Report

**Environment:** `macOS-27.0.1-arm64`, Python `3.11.16`, SQLite (WAL mode)  
**Dataset state:** `6,210` observations (`30 × 207`), `11,007` forecasts, `87` anomalies

| Operation | Median (ms) | p95 (ms) |
| :--- | :--- | :--- |
| DB `get_latest_observations(207)` | `1.51` | `27.84` |
| DB `get_history(100)` | `0.96` | `1.54` |
| API `GET /api/v1/traffic/status` | `7.63` | `15.70` |
| API `GET /api/v1/traffic/latest` | `12.15` | `12.93` |
| API `GET /api/v1/traffic/congestion` | `6.97` | `7.55` |
| API `GET /api/v1/traffic/verification` | `29.70` | `56.92` |
| API `GET /api/v1/traffic/anomalies` | `8.20` | `32.70` |
| API `GET /api/v1/traffic/patterns` | `39.27` | `45.26` |

## Observations & Bottlenecks
- All read endpoints respond comfortably under `60 ms` p95 (well within the `5-minute` / `300,000 ms` sampling interval).
- `GET /api/v1/traffic/patterns` recomputes from NumPy arrays on each request (`39.27 ms` median) and emits a benign `RuntimeWarning: Mean of empty slice` for the `2012-03-11 02:xx` DST spring-forward hour (where all 207 sensors are missing). Caching or suppressing empty-slice warnings would be a simple future optimization.
- Frontend bundle (`dist/assets/index-*.js`): `865.84 kB` (`gzip: 242.60 kB`) including Recharts + Leaflet.
