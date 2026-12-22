# Phase 8 — Stage 1 Data Source Comparison

**Access date:** 2026-12-22  
**Compatibility Gate rule:** A source may feed **forecasts** only if ALL four criteria are verified:
1. Measurement semantics & aggregation interval match training (`5`-min loop-detector speed aggregates).
2. Units are known and convertible exactly.
3. Source sensors map to the `207` METR-LA training sensor IDs via a verified mapping.
4. Geography matches (Los Angeles highway network, Caltrans District 7).

If any criterion fails, the source is **OBSERVATIONS-ONLY** (forecasts disabled and refused by both API and engine).

## Comparison Table

| Source | Coverage | Measurements | Update / Granularity | Historical Access | Auth / Free Tier / Pricing | Rate Limits | Storage / Caching Terms | Compatibility Gate |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **METR-LA Validation Replay** (local Phase 1/2 HDF5) | 207 Los Angeles highway sensors (District 7) | Speed (unit unverified inside HDF5; commonly treated as mph) | 5-min uniform grid | `2012-05-23` → `2012-06-10` (validation split only) | None (local, free) | None (local) | Local research benchmark; upstream agency license **unclear** | **PASS (Replay mode only)** — exact schema, sensors, interval, geography |
| **Caltrans PeMS** ([pems.dot.ca.gov](https://pems.dot.ca.gov)) | California freeways including District 7 (LA) | 5-min station average speed, flow, occupancy (`station_5min`) | 5-min aggregate archives (historical Clearinghouse; bulk downloads) | Extensive multi-year archives | Free account registration with manual approval (1–2 business days); no paid subscription | Reasonable-use portal policy; automated scraping discouraged | Public government agency data; attribution to Caltrans PeMS expected; exact commercial redistribution terms **unverified** | **Partial / Potentially Compatible** — matches interval, geography, and loop semantics *if* current station IDs map to the 207 2012 IDs (must verify after approval) and post-2012 **distribution shift** caveat applies |
| **TomTom Traffic Flow Segment API** ([developer.tomtom.com](https://www.tomtom.com/)) | Global (includes LA and Pune) | Segment current speed, free-flow speed, confidence (probe/GPS-derived, not loop detectors) | Near real-time | Live only on standard tier (historical requires separate *Traffic Stats* license) | API key; free tier ~20,000 req/month for Flow Segment Data (no card upfront); pay-as-you-grow overage | Default ~5 QPS per key (HTTP 429) | Standard terms **prohibit permanent storage/archiving** of real-time flow data; short-lived cache headers only (`max-age=0` typical) | **FAIL (Observations-Only)** — probe segment semantics differ from 5-min loop detectors, no 1:1 verified mapping to 207 METR-LA IDs, and permanent storage prohibited without enterprise license |
| **HERE Traffic API v7** ([developer.here.com](https://www.here.com/)) | Global (includes LA and Pune) | Road-segment flow, jam factor, incidents (probe-derived) | Near real-time | Live only on base plan | API key; Base Plan free allowance ~30,000 transactions/month; ~$2.50 / 1k overage | Dynamic account-level RPS averaged over 5 min (HTTP 429 / 503 with `Retry-After`) | Caching allowed only per HTTP headers; **prohibits** building an independent historical repository or training third-party ML models | **FAIL (Observations-Only)** — different measurement semantics, no 207-sensor mapping, and storage/ML restrictions prohibit archiving |
| **Pune Open Data / PMC / data.gov.in / OpenCity** ([opendata.pmc.gov.in](https://opendata.pmc.gov.in/), [data.gov.in](https://data.gov.in/), [opencity.in](https://opencity.in/)) | Pune, India | Static infrastructure, PMPML transit, vehicle registrations; **no public live speed API** | Static / periodic CSV/JSON via CKAN | Periodic releases only | Public portal (no paid tier); API key optional for data.gov.in | Unverified | Government open-data portal terms (**unverified** per dataset) | **FAIL (Observations-Only / Research)** — no live speed stream, different city/geography, different traffic behavior |

## Terms Summary (Paraphrased)
- **Caltrans PeMS:** Free registration required; no unauthorized scraping or portal overload; credit Caltrans PeMS in publications. Exact automated bulk-ingestion rules and commercial redistribution terms are **unverified** without logging into an approved account.
- **TomTom Traffic API:** Real-time flow data is for immediate display/routing; warehousing or building historical datasets requires a separate historical license.
- **HERE Traffic API v7:** Responses may only be cached per HTTP headers; storing responses to construct historical databases or train external ML models is disallowed under standard developer terms.
- **Pune municipal portals:** Open portals publish static/civic datasets via CKAN APIs; real-time ICCC traffic speed feeds are administrative/police-facing and not publicly exposed.

## Recommendation
1. **Primary operational mode for Stage 2 & Stage 3:** **METR-LA Validation Replay mode** (`historical_replay`, `val` split only, virtual clock). Zero cost, zero external credentials, zero storage-term violations, and passes all 4 compatibility-gate checks.
2. **Optional live source for Stage 4 (only if you choose to register and supply credentials):** **Caltrans PeMS** is the only candidate whose measurement semantics (5-min loop detector speed) and geography (District 7 Los Angeles) align with METR-LA—though station ID continuity from 2012→2026 and post-2012 distribution shift would still need verification.
3. **TomTom / HERE:** Suitable *only* as observations-only display sources if you separately accept their no-permanent-storage / no-ML-training terms; **not recommended** for SQLite warehousing or forecasting.
4. **Pune:** Forecasts remain **disabled** (observations-only research in Stage 4 `pune_feasibility.md`).
