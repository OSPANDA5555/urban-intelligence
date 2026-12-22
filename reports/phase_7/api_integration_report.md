# Phase 7 — API Integration Report

## Backend Integration
- **Dev proxy:** `vite.config.ts` proxies `/api`, `/health`, and `/ready` to `http://127.0.0.1:8000` to avoid CORS issues during local development. Production builds use `VITE_API_BASE_URL` (validated for `http:`/`https:`).
- **Runtime validation:** Every JSON response is parsed with Zod schemas in `frontend/src/api/schemas.ts`. Shape mismatches throw a visible `ApiClientError` with code `schema_mismatch`.
- **Cancellation & timeouts:** `fetchJson` wraps native `fetch` with a 10 s timeout and caller `AbortSignal` so stale responses cannot overwrite newer selections.
- **Connection polling:** `useBackendStatus` polls `/health` and `/ready` every 20 s (`checking`, `ready`, `not_ready`, `unreachable`), pausing when `document.hidden` is true.

## Integrated Endpoints
| Endpoint | Usage |
| --- | --- |
| `GET /health` | Header connection status, loaded model count, available horizons |
| `GET /ready` | Ready vs 503 not-ready state |
| `GET /api/v1/sensors` | 207 verified sensor IDs (Dashboard KPI, Forecasting dropdown, Sensors search) |
| `GET /api/v1/replay` | Approved Option B endpoint returning `input_window` + `15/30/60` min forecasts |
| `GET /api/v1/models` | Model table, SHA-256 digests, input contract, feature order, Phase 5 limitations |

## Live End-to-End Parity Check (Sensor `773869`, Validation Index `100`)
`as_of`: `2012-05-23T15:30:00` (`split: validation_only`)

| Horizon | Predicted | Actual (Historical) | Congestion | 90% Interval (Val Cov) | Backend `curl` Match |
| --- | --- | --- | --- | --- | --- |
| `+15m` | `60.40` | `64.11` | `low` | `[53.70, 67.10]` (`89.8%`) | Exact match |
| `+30m` | `57.99` | `64.50` | `moderate` | `[50.00, 65.98]` (`89.9%`) | Exact match |
| `+60m` | `49.23` | `66.11` | `moderate` | `[39.51, 58.95]` (`90.4%`) | Exact match |
