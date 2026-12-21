# Model Card: xgboost_p5

## Overview
- **Architecture:** XGBoost Regressor (direct multi-horizon, hist tree method)
- **Dataset:** METR-LA (Los Angeles highway loop detectors, Mar 1 – Jun 27, 2012)
- **Data License Status:** **unclear** (per Phase 1 research)
- **Dataset Fingerprint (SHA-256):** `96ae38e88975bda736b80ca2a2d4902a17e03a476d786c3de81d9df5d01f6b21`
- **Artifact SHA-256:** `514e48e028ec313641120a615808a84cd57f19421516ceaadd83e64005a5bd5f`

## Inputs, Targets & Horizons
- **Features:** 23 causal tabular features (lags 0/1/2/3/6/12, trailing 15m/60m rolling stats, cyclical temporal, latest_observed flag, train sensor mean/std)
- **Horizons:** 15 min (3 steps), 30 min (6 steps), 60 min (12 steps)
- **Config Reference:** `configs/phase5.yaml` & `configs/config.yaml`
- **Training Config:** `{'n_estimators': 350, 'max_depth': 9, 'learning_rate': 0.035, 'subsample': 0.85, 'colsample_bytree': 0.8, 'reg_alpha': 1.0, 'reg_lambda': 3.0}`

## Validation Performance (Original Speed Units, Masked Observed Targets)
| Horizon | MAE | RMSE | R² | MAPE % (≥5) |
| ---: | ---: | ---: | ---: | ---: |
| 15 min | 2.9298 | 5.3619 | 0.8436 | 7.6875 |
| 30 min | 3.4904 | 6.3593 | 0.7798 | 9.7332 |
| 60 min | 4.0435 | 7.2287 | 0.7138 | 11.6969 |

## Final Test Performance
> **Test-Set Reuse Disclosure:** The METR-LA test split was evaluated once in Phase 3 and once in Phase 4 for reporting only (never tuned on). Reported test metrics may be slightly optimistic.

| Horizon | MAE | RMSE | R² | MAPE % (≥5) | Rows Eval |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 15 min | 3.0302 | 5.5226 | 0.83 | 7.9246 | 928845 |
| 30 min | 3.5896 | 6.5484 | 0.7611 | 9.9615 | 928230 |
| 60 min | 4.1879 | 7.5007 | 0.6868 | 12.0918 | 927000 |

## Performance Benchmark
- **Device:** `cpu`
- **Full-network median latency (ms):** `19.329`
- **Full-network p95 latency (ms):** `20.508`
- **Model size (MB):** `14.896`
- **Peak RSS (MB):** `1111.31`

## Limitations & Intended Use
- Validated **only** on METR-LA (207 Los Angeles highway sensors, Mar–Jun 2012).
- **Not validated** for other cities, post-2012 traffic patterns, arterial streets, or live incidents.
- High sensor outages (>30 min) remain `NaN` in input features; heavy congestion degrades short-term forecasts.
