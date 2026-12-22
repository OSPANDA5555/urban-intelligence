# Phase 8 — Stage 3 Traffic Pattern Analytics Report

## Methodology
- **Module:** `src/analytics/traffic_patterns.py` (exposed at `GET /api/v1/traffic/patterns`)
- **Data scope:** Observed readings from the **METR-LA training split** (`2012-03-01 00:00:00` to `2012-05-23 07:05:00`, year `2012`).
- **Missing-data treatment:** Missing readings (`0`-encoded zeros / `NaN`) are excluded (`354,180` excluded; `4,611,750` observed).
- **Verified timezone:** `America/Los_Angeles` (verified empirically in Stage 1 via `2012-03-11` DST spring-forward and stable commute troughs).
- **Insight generation:** Strictly **deterministic templates** filled with computed numbers — no LLM-generated text and no unsupported causal claims.

## Key Computed Findings
- **Weekday vs. weekend mean speed:** `57.33` vs. `61.61` (`speed units (unverified)`).
- **Weekday AM trough:** Hour `08:00` (`49.54`).
- **Weekday PM trough:** Hour `17:00` (`46.90`).
- **Lowest-mean-speed sensor (train split):** `771667` (`30.87`).

## Frontend Bugs Caught & Fixed During Live Browser Verification
1. **`TrafficMap.tsx`:** Leaflet `L.map()` initialized before async coordinates mounted `containerRef`; fixed by adding `hasLocated` to the effect dependencies. Verified `207` circle markers, `9/9` OpenStreetMap tiles, and attribution render cleanly.
2. **`TrafficMonitor.tsx`:** Polling closure reset `selectedId` back to the first sensor; fixed with functional updater `setSelectedId((prev) => prev ?? ...)`.
