# Phase 5 Advanced Error Analysis (Validation Only)

> **Notes:** Timestamps are timezone-naive and assumed local time (unverified). Congestion categories are **dataset-relative** (fraction of per-sensor training 95th-pct speed), not an official traffic standard.

## Horizon 15 min (`xgboost_p5`, Validation)
### By Time of Day
| Bucket | Samples | MAE | RMSE | Bias |
| :--- | ---: | ---: | ---: | ---: |
| `evening` | 62458 | 2.1518 | 4.1583 | -0.0374 |
| `evening_peak` | 38433 | 4.0826 | 7.1059 | 0.1096 |
| `midday` | 70267 | 3.2801 | 6.1979 | 0.1974 |
| `morning_peak` | 32777 | 3.4569 | 6.3528 | 0.1408 |
| `night` | 80502 | 2.4628 | 3.7548 | -0.0117 |

### By Day Type
| Day Type | Samples | MAE | RMSE | Bias |
| :--- | ---: | ---: | ---: | ---: |
| `weekday` | 206795 | 3.2098 | 5.7095 | 0.1536 |
| `weekend` | 77642 | 2.1841 | 4.3014 | -0.159 |

### By Congestion Level (Last Observed Input Speed — Known at Forecast Time)
| Level | Samples | MAE | RMSE | Bias |
| :--- | ---: | ---: | ---: | ---: |
| `high` | 16218 | 7.5952 | 10.0588 | 0.6532 |
| `low` | 223490 | 2.0676 | 3.8993 | -0.0311 |
| `moderate` | 28027 | 4.9441 | 7.4359 | 0.2152 |
| `severe` | 16702 | 6.5576 | 9.7539 | 0.5842 |

### By Congestion Level (Realized Target — Diagnostic Only, Biased by Selection)
| Level | Samples | MAE | RMSE | Bias |
| :--- | ---: | ---: | ---: | ---: |
| `high` | 16365 | 7.4947 | 10.2649 | 4.4931 |
| `low` | 223344 | 1.9353 | 3.3674 | -1.0071 |
| `moderate` | 28050 | 4.9843 | 6.7756 | 1.6407 |
| `severe` | 16678 | 8.3139 | 12.5647 | 7.4834 |
