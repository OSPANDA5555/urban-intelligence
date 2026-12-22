# Phase 7 Frontend & Previous-Phase Gate Audit

Generated before writing any frontend code.

## 1. Previous-Phase Gate Verification

- **Git state:** Clean working tree on `main`, synced with `origin/main` (`e629fbb`).
- **Environment:** Node `v26.7.0`, npm `11.19.0`. No existing `frontend/` directory.
- **Tests:** Run as two separate `pytest` invocations (due to the documented macOS dual-`libomp` deadlock between `xgboost` and `torch`):
  - Phases 1–3 + 5 + 6: **`71 passed in 4.85s`**
  - Phase 4 PyTorch: **`14 passed in 2.09s`**
  - Combined total: **`85 passed, 0 failed`**
- **Live Backend Verification (`127.0.0.1:8766`):**
  - `GET /health` → `200 OK` (`status: "ok"`, `app_version: "0.6.0"`, `available_horizons: [15, 30, 60]`, `startup_rss_mb: 377.09`, all 3 `xgboost_p5` models `ready`).
  - `GET /ready` → `200 OK` (`status: "ready"`, `available_horizons: [15, 30, 60]`).
- **Real OpenAPI snapshot saved:** `reports/phase_7/openapi_snapshot.json`.

## 2. Available Endpoints & Real Contract

| Method | Path | Supported? | Notes |
| :--- | :--- | :---: | :--- |
| `GET` | `/health` | Yes | Liveness, app version, per-model status, horizons, startup RSS |
| `GET` | `/ready` | Yes | `200` when all models ready, else `503` |
| `GET` | `/api/v1/models` | Yes | Model names, versions, horizons, SHA-256, feature spec, limitations (from Phase 5 card) |
| `GET` | `/api/v1/sensors` | Yes | 207 valid METR-LA sensor IDs only (no coordinates/locations) |
| `GET` | `/api/v1/replay` | Yes | Read-only historical replay from **validation** split only (`"historical replay, not live"`) |
| `POST` | `/api/v1/predict` | Yes | Single sensor, single horizon (`15`, `30`, or `60`), `13` raw observations |
| `POST` | `/api/v1/predict/multiple` | Yes | Single sensor, all supported horizons (`15`, `30`, `60`) |
| `POST` | `/api/v1/predict/batch` | Yes | Per-item `ok`/`error` isolation, max batch size `64` |

- **OpenAPI Request Schemas:** `PredictRequest`, `MultiHorizonRequest`, `BatchPredictEnvelope`.
- **Single-sensor serving genuinely supported:** Selected model (`xgboost_p5`) is a per-sensor tabular regressor (no graph/network dependency).

## 3. Critical Honest Findings (Must Confirm at Checkpoint 1)

1. **Speed Unit:** Neither `metr-la.h5`, nor `configs/production_manifest.json`, nor the API responses embed an explicit unit string (`"mph"` vs `"km/h"`). It is marked **unverified** inside the raw data. Per Section 5, the frontend must **NOT** hardcode `"km/h"` or `"mph"` without your explicit decision. **Proposed default:** display `"raw speed units (unverified)"`.
2. **Input Window in `/api/v1/replay`:** Currently `GET /api/v1/replay` returns `sensor_id`, `as_of`, and `forecasts` (with `actual_observed_speed`), **not** the 13 raw input `timestamps` and `speeds` array.
   - Without a backend change: the Forecasting page can cleanly show multi-horizon forecasts + `actual_observed_speed` (historical) + 90% conformal bands, with an honest note that the 13-step observed input window is unavailable for plotting.
   - With a **minimal, optional backend addition** (requires your approval): include `input_window: {timestamps, speeds}` in `GET /api/v1/replay` so the Observed vs Predicted chart genuinely plots the 13 observed historical inputs leading up to `as_of`!
3. **Congestion Overview Distribution:** `/api/v1/predict/batch` caps at `64` items per request, so a 207-sensor network-wide distribution is **not** available in one call. Proposed default: show an honest "unavailable" card on Dashboard (or defer network-wide distribution) rather than firing 4 heavy batch calls on page load.
4. **No Map / Coordinates:** `/api/v1/sensors` returns IDs only — no map will be built.
5. **No Evaluation Metrics Endpoint:** `/api/v1/models` exposes model metadata and limitations only (not test MAE/RMSE). Model Information page will show only what the API returns.

## 4. Proposed Pages & User Flows

1. **Dashboard (`/`):** Overview cards (207 sensors, 3 ready models, `[15, 30, 60]` min horizons, latest replay status), Forecast Overview chart (from real `GET /api/v1/replay`), honest unavailable states for unsupported metrics / network-wide congestion distribution.
2. **Forecasting (`/forecasting`):** Select a sensor (`207` IDs from `/api/v1/sensors`), pick a validation replay index (`12` to `5128`, clearly labeled `"historical replay, not live"`), choose a horizon (`15`, `30`, `60` min) or fetch all 3 via `/api/v1/replay` (single flow, zero manual typing of 13 timestamps!). Display every returned field: predicted speed, unit note, congestion badge (text + icon + basis + threshold version), model name/version, forecast timestamp (exact string, timezone unverified), `90%` conformal interval with measured validation coverage, `imputed_fraction`, `warnings`, and `request_id`.
3. **Sensors (`/sensors`):** Searchable list of the 207 METR-LA sensor IDs from `GET /api/v1/sensors`, with a quick link to `/forecasting?sensor=<id>`. No invented locations or map.
4. **Model Information (`/models`):** Real metadata from `GET /api/v1/models` — names, versions, horizons, SHA-256 digests, feature order, input contract, limitations parsed from Phase 5 model cards, and a persistent historical METR-LA limitation notice.
