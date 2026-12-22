# Phase 8 — Known Limitations & Blockers

1. **Live provider blocked:** No external credentials were supplied. Caltrans PeMS requires manual account approval (1–2 business days) and post-2012 station ID continuity verification. TomTom and HERE standard terms restrict permanent storage/archiving and ML training.
2. **Pune forecasts disabled:** No public live speed API exists for Pune, and Pune fails the compatibility gate. Retraining/transfer learning is out of scope in Phase 8.
3. **Speed unit unverified in raw HDF5:** METR-LA values are labeled `speed units (unverified)` throughout.
4. **No ground-truth incident labels:** Anomaly detection reports alert counts and rates (`4.03` alerts/sensor/day) only — never precision, recall, or false-positive rates.
5. **Licensing status unclear:** DCRNN repository code is MIT; underlying METR-LA traffic and sensor-coordinate data licenses remain `unclear`.
6. **Security audits:** `pip-audit` is not installed in `.venv`. Frontend `npm audit` retains `11` advisories requiring breaking major upgrades (`react-router-dom@7`, `zod@4`).
7. **Bundle size:** Single Vite JS bundle (`865.84 kB` / gzip `242.60 kB`) due to Recharts + Leaflet; lazy route code-splitting is deferred.
8. **macOS dual-`libomp`:** `xgboost` tests and `torch` tests must run in separate `pytest` invocations.
