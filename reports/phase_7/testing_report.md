# Phase 7 — Testing & Build Report

## Typecheck (`npm run typecheck`)
- Command: `tsc --noEmit` (`strict: true`)
- Result: Passed with 0 errors.

## Unit & Component Tests (`npm test`)
- Runner: Vitest v2.1.9 + React Testing Library + jsdom
- Result: **3 test files passed (3), 13 tests passed (13)** in `1.12s`.
  - `tests/schemas.test.ts` (3): unverified speed unit label, valid replay payload with `null` reading, schema mismatch rejection.
  - `tests/api.test.ts` (4): Phase 6 error mapping with `request_id`, visible `schema_mismatch`, HTTP `503` handling on `/ready`, `/api/v1/replay` query params.
  - `tests/components.test.tsx` (6): `CongestionBadge` (active + null/unavailable), `Dashboard` unavailable network congestion state, `Forecasting` submit/raw timestamp/XSS plain-text warnings, `Sensors` filtering, `ModelInformation` limitations & notice.

## Production Build (`npm run build`)
- Vite v6.4.6 built cleanly in `1.50s` (`2019 modules transformed`).
- Bundle sizes:
  - `dist/index.html`: `0.50 kB` (`gzip: 0.34 kB`)
  - `dist/assets/index-BbEEjXVp.css`: `21.17 kB` (`gzip: 4.78 kB`)
  - `dist/assets/index-CkbwU6lx.js`: `693.45 kB` (`gzip: 193.19 kB`)

## Live Browser Verification
Verified against live FastAPI (`127.0.0.1:8000`) and Vite (`127.0.0.1:5173`):
- Dashboard (`/`): `API Ready`, `207` sensors, `3 / 3` models, `15m, 30m, 60m` horizons, `Unavailable` network congestion card, Sample Forecast Overview chart rendered.
- Forecasting (`/forecasting`): Sensor `773869` / index `100` forecast values matched `curl` output verbatim (`60.40`, `57.99`, `49.23`).
- Sensors (`/sensors`): All 207 sensors rendered; filtering by `767` narrowed to 24 matching sensors.
- Model Information (`/models`): Dataset notice, 13-step / 5-min / 23-feature contract, 3 ready `xgboost_p5` rows, SHA-256 prefixes, feature badges, and Phase 5 limitations rendered.
- Console errors / uncaught exceptions: None.

## Security Audit (`npm audit`)
- Runtime dependencies (`npm audit --omit=dev`): **3 vulnerabilities** (1 moderate, 2 high):
  - `react-router` / `react-router-dom` (`6.28.0`): fix requires breaking upgrade to `react-router-dom@7.x`.
  - `zod` (`<4.6.6`): fix requires breaking upgrade to `zod@4.x`.
- Full audit including dev dependencies: **11 total** (4 moderate, 4 high, 3 critical).
- No `--force` breaking upgrades were applied silently.
