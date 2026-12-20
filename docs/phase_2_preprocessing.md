# Urban Intelligence — Phase 2 Preprocessing & Feature Engineering

## 1. Objective & Design Decisions

Phase 2 converts the raw, validated **METR-LA** HDF5 matrix (`34,272 × 207`, 5-minute intervals) into deterministic, leakage-free, `float32` tensors and metadata ready for Phase 3 baseline modeling and later sequence/graph models. No ML models are trained in Phase 2, and no `.pkl` files are ever loaded or unpickled.

Key design decisions grounded in Phase 1 EDA:

- **Single source of paths and parameters:** Filesystem paths come exclusively from `configs/config.yaml`. Preprocessing parameters live in `configs/preprocessing.yaml` (no hardcoded paths).
- **Missing-value encoding:** Phase 1 confirmed `0` `NaN` values and `575,302` zeros (`8.1094%`) in METR-LA. All `0.0` readings are converted to `NaN` with a boolean `observed_mask` saved alongside the data.
- **Causal imputation only:** Forward-fill with `max_ffill_gap = 6` steps (30 minutes). Longer outages remain `NaN` (`486,869` remaining `NaN`, `6.8628%` of all cells) rather than being fabricated. `allow_train_only_interpolation` defaults to `false`.
- **Targets are never imputed:** `targets_raw_{train,val,test}.npy` retains `NaN` where missing so later phases compute losses and metrics strictly over observed entries.
- **Sensor order preserved:** All `207` sensors are retained in their original column order (`sensors_dropped = 0`). The `8` sensors exceeding `15%` missing readings are flagged in `manifest.json` (`769405`, `760987`, `769418`, `716955`, `717481`, `718076`, `716939`, `717510`) and deferred for later modeling decisions.
- **Outliers flagged, not deleted:** Thresholds are fitted on observed training values only (`IQR = [43.31, 80.42]`, `domain = [0.00, 120.00]`). Rolling z-score uses strictly trailing windows (`center=False`, `window=12`, `min_periods=6`). Domain-invalid count is `0`; `787,502` IQR flags represent legitimate congestion below `43.31` and are preserved untouched (`values_modified = false`).
- **Peak-hour definition:** Grounded in Phase 1 EDA, weekday AM peak is `[07, 10)` (`mean 52.00`) and PM peak is `[16, 19)` (`mean 48.24`).
- **Timezone & DST:** METR-LA timestamps are timezone-naive (`tz=None`) with `288` continuous rows on the US DST spring-forward date (`2012-03-11`). No DST adjustment is injected.

## 2. Chronological Split & DCRNN Benchmark Note

The time axis is split **before** fitting outlier thresholds, fitting the scaler, or constructing sliding windows:

| Split | Index Range | Rows | Timestamp Range | Windows (`in=12, out=12`) |
| :--- | :--- | ---: | :--- | ---: |
| `train` (70%) | `[0, 23990)` | 23,990 | `2012-03-01 00:00:00` → `2012-05-23 07:05:00` | 23,967 |
| `val` (15%) | `[23990, 29131)` | 5,141 | `2012-05-23 07:10:00` → `2012-06-10 03:30:00` | 5,118 |
| `test` (15%) | `[29131, 34272)` | 5,141 | `2012-06-10 03:35:00` → `2012-06-27 23:55:00` | 5,118 |

> **DCRNN Benchmark Split Verification:** Directly inspected from `liyaguang/DCRNN/master/scripts/generate_training_data.py`, the upstream benchmark uses `num_train = round(num_samples * 0.7)`, `num_test = round(num_samples * 0.2)`, `num_val = num_samples - num_test - num_train` (**70% / 10% / 20%**). `configs/preprocessing.yaml` defaults to `0.70 / 0.15 / 0.15` and can reproduce `0.70 / 0.10 / 0.20` by changing the three ratio fields.

## 3. Normalization

- Method: `standard` (`TrafficScaler`), scope: `global` (preserves relative speed differences across highway sensors and prevents low-variance sensors from amplifying noise).
- Fitted strictly on **observed training values** (`4,611,750` entries): `mean = 58.5843`, `std = 12.8229`.
- Sin/cos encodings, binary flags (`is_weekend`), and `observed_mask` are **not** scaled.
- Persisted as plain JSON in `data/processed/metr-la/scaler.json` (never pickle or joblib).

## 4. Feature Views & Sequence Geometry

1. **Sequence tensor view** (`features_{split}.npy`, `float32`, shape `(time, 207, 6)`):
   `['speed_scaled', 'sin_time_of_day', 'cos_time_of_day', 'dow_sin', 'is_weekend', 'observed_mask']`.
2. **Tabular historical view** (`src/features/historical_features.py`):
   `lag_1`, `lag_2`, `lag_3` plus strictly trailing rolling `mean`, `std`, `min`, `max` for `15m` (3 steps) and `60m` (12 steps).
3. **On-the-fly sequence windowing** (`TrafficWindowDataset`):
   `input_steps = 12` (60 min). Forecast horizons derived from measured `5.0 min` interval: `[15, 30, 60]` min → `[3, 6, 12]` steps (0-based target indices `[2, 5, 11]`).

## 5. Temporal Leakage Prevention

- **Split-first rule:** Split boundaries are computed before fitting outlier thresholds, scalers, or window datasets.
- **Causal imputation:** `ffill(limit=6)` uses strictly past values (`<= t`).
- **Trailing windows:** All rolling statistics use `center=False`.
- **On-the-fly split-local windows:** `TrafficWindowDataset` never crosses split boundaries.
- **Concrete automated tests:**
  - `test_future_perturbation_no_leakage`
  - `test_scaler_isolation_ignores_val_and_test`
  - `test_window_boundary_isolation`
  - `test_imputation_causality`
  - `test_pipeline_reproducibility_identical_hashes`
