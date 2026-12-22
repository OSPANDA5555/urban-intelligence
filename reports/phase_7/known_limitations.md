# Phase 7 — Known Limitations

1. **Speed unit unverified:** Neither the raw `metr-la.h5` file nor the Phase 6 API exposes a verified unit string (`mph` vs `km/h`), so the UI labels values `speed units (unverified)`.
2. **Historical replay only:** All predictions are historical replay from the METR-LA validation split (2012, timezone-naive). No live traffic feed exists.
3. **No network-wide congestion distribution:** `POST /api/v1/predict/batch` caps requests at `64` items, fewer than the `207` sensors. The Dashboard displays an explicit `Unavailable` state rather than partial/fabricated stats.
4. **No map or sensor coordinates:** `GET /api/v1/sensors` serves IDs only.
5. **No evaluation metrics endpoint:** `GET /api/v1/models` exposes metadata and limitations only, not MAE/RMSE numbers.
6. **Raw Markdown in Phase 5 limitations text:** Model card limitation bullets rendered as plain text (for XSS safety) show literal `**...**` and backtick characters from the backend strings.
7. **Bundle size warning:** Vite notes the single JS chunk (`693.45 kB`, `gzip: 193.19 kB`) exceeds 500 kB due to Recharts; code-splitting can be added in a future phase if needed.
8. **npm audit findings:** 3 runtime advisories (`react-router-dom`, `zod`) and 8 dev-only advisories remain because their fixes require breaking major upgrades.
9. **Local dev StrictMode aborts:** React 18 StrictMode double-invokes mount effects in development, producing harmless `net::ERR_ABORTED` entries in browser DevTools for cancelled initial fetches; active requests return HTTP `200`.
