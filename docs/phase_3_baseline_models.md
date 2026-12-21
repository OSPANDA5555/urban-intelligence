# Urban Intelligence — Phase 3 Baseline Models & Evaluation

## 1. Problem Definition & Experimental Protocol

- **Dataset:** **METR-LA** (processed Phase 2 artifacts, fingerprint `96ae38e88975bda736b80ca2a2d4902a17e03a476d786c3de81d9df5d01f6b21`).
- **Strategy:** Direct supervised regression (one model per forecast horizon).
- **Horizons:** Derived from the measured `5.0 min` sampling interval:
  - `15 min` → **3 steps**
  - `30 min` → **6 steps**
  - `60 min` → **12 steps**
- **Observed-target rule:** Models train and evaluate strictly on rows where the target is observed (`targets_raw_*.npy` masked by `observed_mask_*.npy`). Every model is evaluated on the **identical** row set per horizon.
- **Features (23 total, float32, strictly causal `<= t`):**
  - `speed_t`, `lag_1`, `lag_2`, `lag_3`, `lag_6`, `lag_12`
  - Trailing rolling `mean`, `std`, `min`, `max` for `15m` and `60m` windows (`center=False`)
  - `sin_time_of_day`, `cos_time_of_day`, `sin_dow`, `cos_dow`, `is_weekend`, `is_peak_hour`
  - `latest_observed` flag
  - `sensor_train_mean`, `sensor_train_std` (computed strictly on observed training targets)
- **No graph/adjacency files or `.pkl` files** were loaded in Phase 3. No deep-learning models were trained.

## 2. Final Fit & Test-Set Gate Policy

- Final models were trained on the **training split only** (`train_ratio = 0.70`, `val_ratio = 0.15`, `test_ratio = 0.15`).
- Hyperparameter selection and early stopping (XGBoost) used **validation data only**.
- Frozen configurations were written to `reports/phase_3/frozen_configs.json` (SHA-256 `bff0c4f54eefdf88abda20da35dd802afa479b5b47bf8e4dc171bf988fc7d269`).
- Final test evaluation ran **once** after explicit user `"approved"`, enforced by `src/models/evaluation/test_gate.py`.

## 3. Validation vs One-Shot Test Summary (XGBoost Winner)

| Horizon | Split | MAE | RMSE | R² | MAPE % (≥5) | MAE vs Persistence | Rows Evaluated |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 15 min | val | 2.9494 | 5.3870 | 0.8421 | 7.7268 | +12.48% | 284,437 |
| 15 min | test | 3.0504 | 5.5476 | 0.8285 | 7.9737 | +11.95% | 928,845 |
| 30 min | val | 3.5221 | 6.3965 | 0.7772 | 9.8119 | +12.76% | 284,587 |
| 30 min | test | 3.6276 | 6.5918 | 0.7579 | 10.0561 | +12.74% | 928,230 |
| 60 min | val | 4.1258 | 7.3240 | 0.7062 | 11.9353 | +18.97% | 285,041 |
| 60 min | test | 4.2792 | 7.5995 | 0.6785 | 12.3490 | +19.47% | 927,000 |

Full model tables are saved in `reports/phase_3/validation_comparison.csv` and `reports/phase_3/test_comparison.csv`.

> **Benchmark comparison caveat:** Published DCRNN numbers use a `70/10/20` chronological split and specific masked-metric implementations; they are therefore **not directly comparable** to this `70/15/15` split and are marked **unverified** for direct ranking.

## 4. Artifact Serialization & Security

All 18 model artifacts are stored locally under `models/baseline/<model_name>/` (gitignored) with metadata JSON and SHA-256 digests verified before every load:

- `xgboost`: native `.json`
- `linear_regression`, `persistence`, `historical_average`: `.json`
- `random_forest`, `hist_gradient_boosting`: local `.joblib` (SHA-256 verified before load)

## 5. Key Analytical Findings

- **Linear Regression** beats persistence at `15 min` (`+3.52%` test MAE) but trails persistence at `30 min` (`-0.07%`) and `60 min` (`-1.84%`).
- **Historical Average** trails persistence at `15 min` (`-42.92%`) and `30 min` (`-28.35%`), but beats persistence at `60 min` (`+7.03%`).
- **Grouped Permutation Importance (validation subsample, XGBoost):** short-term lags dominate at `15 min` (`+3.6329` MAE), whereas rolling statistics (`+2.0865`), temporal features (`+1.9586`), and sensor stats (`+1.8844`) overtake lags (`+1.6577`) at `60 min`.
- **Sensor-level errors:** All `207` sensors met the `>= 500` observed-sample threshold (`0` insufficient). At `15 min` validation, best sensor MAE is `1.0848` (`767495`), worst is `5.5697` (`718496`). High missing rate does not strictly imply high error (e.g., sensor `718076` has `22.99%` train missing rate yet ranks in the top-10 lowest MAE at `1.4410`).

## 6. Known Limitations

- Neighbor-sensor spatial features are intentionally deferred because the adjacency matrix is not loaded in Phase 3.
- Compute-budget subsampling was applied to training (`4,000` strided timestamps for linear/GBDT; `1,200` for Random Forest) to keep laptop runtime under 5 minutes without a GPU.
- `xgboost` on macOS required `brew install libomp`.
- `historical_average` JSON files are large (~10–12 MB) because each `(sensor, time-of-week)` slot is stored as a JSON key.
