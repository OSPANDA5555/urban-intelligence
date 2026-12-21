# Model Card: graph_temporal_p5

## Overview
- **Architecture:** GraphTemporalGRU (fixed random-walk normalized road-network adj + shared-weight GRU)
- **Dataset:** METR-LA (Los Angeles highway loop detectors, Mar 1 – Jun 27, 2012)
- **Data License Status:** **unclear** (per Phase 1 research)
- **Dataset Fingerprint (SHA-256):** `96ae38e88975bda736b80ca2a2d4902a17e03a476d786c3de81d9df5d01f6b21`
- **Artifact SHA-256:** `f72b5bb159e1b28f4e5eaa5a1d3608ae3320bcf847dac9de5b9ca2ca51350073`

## Inputs, Targets & Horizons
- **Features:** (12, 207, 6) sequence tensor: speed_scaled, sin/cos time_of_day, sin_dow, is_weekend, observed_mask
- **Horizons:** All 12 steps predicted jointly; 15m (step 3), 30m (step 6), 60m (step 12)
- **Config Reference:** `configs/phase5.yaml` & `configs/config.yaml`
- **Training Config:** `{'hidden_size': 64, 'num_layers': 1, 'dropout': 0.0, 'lr': 0.001, 'weight_decay': 0.0001, 'batch_size': 64, 'seed': 2024}`

## Validation Performance (Original Speed Units, Masked Observed Targets)
| Horizon | MAE | RMSE | R² | MAPE % (≥5) |
| ---: | ---: | ---: | ---: | ---: |
| 15 min | 3.0778 | 5.6204 | 0.8285 | 7.9659 |
| 30 min | 3.632 | 6.8792 | 0.7425 | 9.9353 |
| 60 min | 4.4883 | 8.3832 | 0.6159 | 13.1739 |

## Final Test Performance
> **Test-Set Reuse Disclosure:** The METR-LA test split was evaluated once in Phase 3 and once in Phase 4 for reporting only (never tuned on). Reported test metrics may be slightly optimistic.

| Horizon | MAE | RMSE | R² | MAPE % (≥5) | Rows Eval |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 15 min | 3.1732 | 5.7806 | 0.814 | 8.2365 | 927250 |
| 30 min | 3.7669 | 7.0836 | 0.7207 | 10.2887 | 927235 |
| 60 min | 4.6919 | 8.6805 | 0.5805 | 13.6662 | 927205 |

## Performance Benchmark
- **Device:** `mps`
- **Full-network median latency (ms):** `1.397`
- **Full-network p95 latency (ms):** `5.035`
- **Model size (MB):** `0.269`
- **Peak RSS (MB):** `526.11`

## Limitations & Intended Use
- Validated **only** on METR-LA (207 Los Angeles highway sensors, Mar–Jun 2012).
- **Not validated** for other cities, post-2012 traffic patterns, arterial streets, or live incidents.
- High sensor outages (>30 min) remain `NaN` in input features; heavy congestion degrades short-term forecasts.
