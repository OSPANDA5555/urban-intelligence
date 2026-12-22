# Urban Intelligence — Phase 6 Prediction Engine & Backend API

## 1. Overview

Phase 6 serves the **Phase 5 selected production model (`xgboost_p5`, `phase5-opt-v1`)** across all three forecast horizons (`15 min`, `30 min`, `60 min`) via a reusable `PredictionEngine` and a strict, security-minded **FastAPI** REST API (`src/serving/api.py`).

- **Zero retraining** inside the API.
- **Zero `torch` / adjacency `.npz` dependency** at serving time (no macOS dual-`libomp` deadlock).
- **Fail-closed SHA-256 verification** before every artifact load against both metadata JSON and `configs/production_manifest.json`.
- **Single source of configuration:** `configs/config.yaml` (paths), `configs/serving.yaml` (parameters), `configs/production_manifest.json` (selected models, conformal radii, limitations parsed from Phase 5 model card), `configs/congestion_reference.json` (train-only free-flow speed proxy & threshold version).

## 2. Running Locally

```bash
source .venv/bin/activate
uvicorn src.serving.api:app --host 127.0.0.1 --port 8000
```

Environment variables (optional):
- `URBAN_INTEL_CORS_ORIGINS`: comma-separated explicit origin allowlist (never `*` with credentials).
- `URBAN_INTEL_API_KEY`: if set, required in `X-API-Key` header (verified via `secrets.compare_digest`). Off by default for local development.

## 3. Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Liveness status, app version, per-model load status, available horizons, startup RSS |
| `GET` | `/ready` | `200` only when all selected models loaded & verified; else `503` |
| `GET` | `/api/v1/models` | Public metadata & limitations parsed from Phase 5 model card (no filesystem paths) |
| `GET` | `/api/v1/sensors` | List of the 207 valid METR-LA training sensor IDs |
| `GET` | `/api/v1/replay` | Read-only historical replay from **validation** split only (`"historical replay, not live"`) |
| `POST` | `/api/v1/predict` | Single sensor, single horizon (`15`, `30`, or `60`) |
| `POST` | `/api/v1/predict/multiple` | Single sensor, all supported horizons (`15`, `30`, `60`) |
| `POST` | `/api/v1/predict/batch` | Independent items; outer envelope validated (`422` / `413`), per-item `ok`/`error` isolation |

## 4. Input Contract Summary

- `sensor_id`: must be one of the `207` METR-LA training sensors.
- `timestamps`: exactly **`13`** strictly increasing ISO-8601 strings spaced **`5` minutes** apart (required because `xgboost_p5` uses `lag_12` plus `speed_t`). Timezone-naive, assumed local time (**unverified**).
- `speeds`: exactly **`13`** positive finite floats or `null` for missing readings. Zero and negative speeds are **rejected (`422`)** instructing clients to send `null`.
- Missing fraction > `50%` rejected (`422`). Causal forward-fill uses Phase 2 `impute_causal(..., max_ffill_gap=6)`.
- Responses include `imputed_fraction`, `warnings`, `model_name`, `model_version`, dataset-relative `congestion` category (labeled `"dataset-relative, not an official traffic standard"`), and Phase 5 `90%` split conformal `prediction_interval` with measured validation coverage.
