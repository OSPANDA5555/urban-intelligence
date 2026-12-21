# Model Card: hist_gradient_boosting_p5

## Overview
- **Architecture:** scikit-learn HistGradientBoostingRegressor (direct multi-horizon)
- **Dataset:** METR-LA (Los Angeles highway loop detectors, Mar 1 – Jun 27, 2012)
- **Data License Status:** **unclear** (per Phase 1 research)
- **Dataset Fingerprint (SHA-256):** `96ae38e88975bda736b80ca2a2d4902a17e03a476d786c3de81d9df5d01f6b21`
- **Artifact SHA-256:** `e6ccadec7268ae21e8bc53c1b03d47c162269574c1e0a98e3166d0f8412825b8`

## Inputs, Targets & Horizons
- **Features:** 23 causal tabular features (identical to xgboost_p5)
- **Horizons:** 15 min (3 steps), 30 min (6 steps), 60 min (12 steps)
- **Config Reference:** `configs/phase5.yaml` & `configs/config.yaml`
- **Training Config:** `{'max_iter': 350, 'max_depth': 9, 'learning_rate': 0.035, 'min_samples_leaf': 15, 'l2_regularization': 2.0}`

## Validation Performance (Original Speed Units, Masked Observed Targets)
| Horizon | MAE | RMSE | R² | MAPE % (≥5) |
| ---: | ---: | ---: | ---: | ---: |
| 15 min | 2.979 | 5.4271 | 0.8397 | 7.7992 |
| 30 min | 3.5939 | 6.4848 | 0.771 | 10.0034 |
| 60 min | 4.2644 | 7.4728 | 0.6942 | 12.3417 |

## Final Test Performance
> **Test-Set Reuse Disclosure:** The METR-LA test split was evaluated once in Phase 3 and once in Phase 4 for reporting only (never tuned on). Reported test metrics may be slightly optimistic.

| Horizon | MAE | RMSE | R² | MAPE % (≥5) | Rows Eval |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 15 min | 3.0794 | 5.5831 | 0.8263 | 8.0376 | 928845 |
| 30 min | 3.6994 | 6.6613 | 0.7528 | 10.228 | 928230 |
| 60 min | 4.4339 | 7.748 | 0.6658 | 12.765 | 927000 |

## Performance Benchmark
- **Device:** `cpu`
- **Full-network median latency (ms):** `30.676`
- **Full-network p95 latency (ms):** `49.277`
- **Model size (MB):** `0.527`
- **Peak RSS (MB):** `1111.31`

## Limitations & Intended Use
- Validated **only** on METR-LA (207 Los Angeles highway sensors, Mar–Jun 2012).
- **Not validated** for other cities, post-2012 traffic patterns, arterial streets, or live incidents.
- High sensor outages (>30 min) remain `NaN` in input features; heavy congestion degrades short-term forecasts.
