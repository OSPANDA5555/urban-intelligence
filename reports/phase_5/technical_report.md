# Urban Intelligence — Phase 5 Technical Report

## 1. Scope & Summary

Phase 5 completed the **model audit**, **pre-written mechanical selection rule**, **narrow hyperparameter refinement**, **paired daily-block bootstrap**, **advanced slice-based error analysis**, **causal split conformal prediction intervals**, **input-only robustness testing**, **standardized hardware/software benchmarking**, **programmatic model cards**, and **one-shot final test evaluation** on **METR-LA**.

No API, frontend, or deployment layer was built (Phase 5 scope only).

## 2. Model Audit Findings (Checkpoint 1)

- All **15/18** non-RF Phase 3 artifacts and all **3/3** Phase 4 DL checkpoints reproduced recorded validation MAE/RMSE with `diff = 0.00000` (SHA-256 verified).
- **1 bug found (`random_forest` only):** `model_registry.py` serialized only `rf.estimator` without `rf.feature_medians`, causing minor drift on reload (`30m RMSE diff = 0.01480`, `60m RMSE diff = 0.00790`). Original Phase 3/4 artifacts were left untouched.

## 3. Optimization & Selection Results

- Pre-written selection rule (`configs/phase5.yaml`) chose **`xgboost_p5`** (`mean validation MAE = 3.4879`), beating `hist_gradient_boosting_p5` (`3.6124`) and `graph_temporal_p5` (3-seed mean `3.7744`).
- Paired daily-block bootstrap (19 day blocks, 500 resamples, 95% CI) confirmed `xgboost_p5` significantly beat Phase 3 `xgboost` at every horizon:
  - `15m`: `-0.0195 [-0.0237, -0.0151]`
  - `30m`: `-0.0317 [-0.0410, -0.0209]`
  - `60m`: `-0.0823 [-0.1032, -0.0589]`

## 4. Final One-Shot Test Results (Original Units, Masked Targets)

> **Test-Set Reuse Disclosure:** The METR-LA test split was evaluated once in Phase 3 and once in Phase 4 for reporting only (never tuned on). Numbers may be slightly optimistic.

| Horizon | `xgboost_p5` MAE / RMSE / R² | `hist_gradient_boosting_p5` MAE / RMSE / R² | `graph_temporal_p5` MAE / RMSE / R² |
| ---: | :--- | :--- | :--- |
| 15 min | **3.0302** / **5.5226** / 0.8300 | 3.0794 / 5.5831 / 0.8263 | 3.1732 / 5.7806 / 0.8140 |
| 30 min | **3.5896** / **6.5484** / 0.7611 | 3.6994 / 6.6613 / 0.7528 | 3.7669 / 7.0836 / 0.7207 |
| 60 min | **4.1879** / **7.5007** / 0.6868 | 4.4339 / 7.7480 / 0.6658 | 4.6919 / 8.6805 / 0.5805 |

## 5. Error Analysis, Uncertainty, Robustness & Benchmarking

- **Error analysis (`15m` val, `xgboost_p5`):** Evening peak (`4.0826`) and high/severe congestion (`7.5952` / `6.5576` on last observed input) have markedly higher errors than night (`2.4628`) or low congestion (`2.0676`). Timestamps are timezone-naive (assumed local, unverified). Congestion categories are dataset-relative, not an official traffic standard.
- **Conformal intervals (50/50 causal validation split):** `80%` nominal achieved **`79.69% / 80.08% / 80.82%`**; `90%` nominal achieved **`89.81% / 89.86% / 90.38%`**.
- **Robustness (input-only corruption, SHA-256 unchanged):** Missing `10% / 30%` degraded `xgboost_p5` `15m` MAE by `+1.08% / +4.26%`; noise `10%σ / 30%σ` by `+1.34% / +9.53%`; 6-step whole-sensor outage (20 sensors) by `+0.05%`.
- **Full-network latency (207 sensors vs `300,000 ms` 5-min budget):** `graph_temporal_p5` (`mps`) **`1.397 ms`** median (`0.269 MB`); `xgboost_p5` (`cpu`) **`19.329 ms`** median (`14.896 MB`); `hist_gradient_boosting_p5` (`cpu`) **`30.676 ms`** median (`0.527 MB`).
- **Environment:** macOS-27.0.1-arm64, 8 logical CPUs, 16.0 GB RAM, Python 3.11.16, `torch==2.16.0`, `xgboost==3.2.0`, `scikit-learn==1.9.1`, `numpy==2.4.6`.

## 6. Remaining Limitations

- Validated **only** on METR-LA (207 LA highway sensors, Mar–Jun 2012); data license status remains **unclear**.
- On macOS Apple Silicon, importing `xgboost` and `torch` in the same Python process deadlocks due to dual `libomp` runtimes; ML and DL runners/test suites are executed in separate processes.
- Test set was reused across Phases 3, 4, and 5 (reported only, never tuned on).
