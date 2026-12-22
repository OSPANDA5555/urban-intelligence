# Phase 8 — Pune Traffic Forecasting Feasibility Report

**Status:** Research only. **Pune forecasts are DISABLED.** Both the Phase 6 prediction engine and the Phase 8 compatibility gate strictly reject Pune sensor/segment identifiers.

## 1. Available Pune Data Sources (Assessed 2026-12-22)
| Source | Coverage | Live Speed Feed? | API / Auth | Storage / Licensing Terms |
| :--- | :--- | :--- | :--- | :--- |
| **PMC Open Data Portal** ([opendata.pmc.gov.in](https://opendata.pmc.gov.in/)) | Pune Municipal Corporation | **No** (static/civic datasets: roads, PMPML transit, vehicle registrations) | CKAN REST API | Portal dataset terms (**unverified** per dataset) |
| **data.gov.in** ([data.gov.in](https://data.gov.in/)) | India national | **No** public live Pune speed API | Optional API key | Government open-data terms (**unverified** per dataset) |
| **OpenCity.in** ([opencity.in](https://opencity.in/)) | Aggregated Indian cities | **No** (catalogs static mobility/GIS datasets) | Download / CKAN | Varies by source (**unverified**) |
| **Pune Smart City / ICCC** | Administrative traffic monitoring | Internal/police-facing; **not publicly exposed** | Not available publicly | Not public |
| **TomTom Traffic Flow Segment API** | Global including Pune | Yes (probe-derived segment speeds) | API key (free tier ~20k req/month; overage paid) | Standard terms **prohibit permanent storage/archiving** |
| **HERE Traffic API v7** | Global including Pune | Yes (probe-derived segment speeds) | API key (free ~30k tx/month; overage paid) | Prohibits building historical DBs or training third-party ML models |

## 2. Why Existing METR-LA Models Cannot Forecast Pune
1. **Sensor mapping failure:** Existing models expect the exact `207` Los Angeles District 7 sensor IDs.
2. **Measurement semantics mismatch:** METR-LA uses 5-minute loop-detector highway aggregates; commercial Pune feeds use probe/GPS road-segment estimates.
3. **Geography & traffic behavior shift:** Pune has mixed arterial/junction traffic, two-wheelers, auto-rickshaws, non-lane-based flow, and no DST (`Asia/Kolkata`, UTC+5:30), completely outside METR-LA's 2012 LA freeway distribution.
4. **Compatibility gate:** Fails `semantics_and_interval`, `sensor_mapping_verified`, and `geography_matches`.

## 3. Path to Future Pune Support
To legitimately forecast Pune in a future phase:
1. Secure a licensed, archivable Pune traffic speed feed (or municipal partnership with PMC/ICCC) whose terms explicitly allow storage and ML training.
2. Collect observations continuously (observations-only mode) to build a multi-month Pune validation & training dataset.
3. Verify segment IDs, coordinate bounds, units (`km/h`), and missing-value encoding.
4. Train/evaluate new models specifically for Pune (retraining/transfer learning is **out of scope** in Phase 8).
