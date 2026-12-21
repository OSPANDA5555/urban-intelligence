# Phase 5 Input-Only Robustness Report (Validation, `xgboost_p5` 15m)

Original Phase 2 arrays verified unchanged via SHA-256 (`raw_data_integrity_verified: True`).

| Corruption | Clean MAE | Corrupted MAE (mean ± std) | Degradation (abs) | Degradation (%) |
| :--- | ---: | ---: | ---: | ---: |
| `missing_10pct` | 3.4462 | 3.4833 ± 0.0034 | +0.0371 | +1.08% |
| `missing_30pct` | 3.4462 | 3.593 ± 0.006 | +0.1468 | +4.26% |
| `noise_10pct_std` | 3.4462 | 3.4923 ± 0.0009 | +0.0461 | +1.34% |
| `noise_30pct_std` | 3.4462 | 3.7746 ± 0.0014 | +0.3284 | +9.53% |
| `sensor_outage_6steps_20sensors` | 3.4462 | 3.4481 ± 0.0012 | +0.0019 | +0.05% |
