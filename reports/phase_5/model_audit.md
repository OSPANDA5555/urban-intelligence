# Phase 5 Model Audit & Previous-Phase Gate Report

Generated before any Phase 5 optimization or evaluation.

## 1. Previous-Phase Gate Verification

- **Git state:** Clean working tree on `main`, synced with `origin/main` (`e67f2f0`).
- **Tests:** Run as two separate `pytest` invocations due to the documented macOS dual-`libomp` deadlock between `xgboost` and `torch`:
  - Phases 1–3 suite: **`53 passed in 2.15s`**
  - Phase 4 PyTorch suite: **`14 passed in 2.06s`**
  - Combined total: **`67 passed, 0 failed`**
- **Phase 2 artifacts:** All processed arrays, boolean observed/imputed/outlier masks, pickle-free `<U19` `timestamps.npy`, `sensor_ids.json`, `scaler.json`, `validation_report.json`, and `manifest.json` exist and are unchanged.
  - Chronological splits verified: `train [0, 23990)` < `val [23990, 29131)` < `test [29131, 34272)`.
  - Scaler fitted strictly on observed training values (`mean=58.5843, std=12.8229`).
  - Raw targets retain `NaN` strictly where `observed_mask == False`.
  - Sensor order preserved (`207/207`, `0` dropped).
- **Adjacency cache (`adj_mx.npz`):** SHA-256 `72865d23e4347989f028bab9e61e54bad62dfd3221a24596868be7ca943f389f`, square `[207, 207]`, finite non-negative, **exact 207/207 sensor ID order match** with Phase 2 `sensor_ids.json`.

## 2. Phase 3 Artifact Audit (All 18 Artifacts)

Reloaded via `load_model_artifact()` (SHA-256 verified before load) and evaluated on the exact Phase 3 validation slice (`max_timestamps=1500`). Tolerance: `0.005` on MAE and RMSE.

| Model | Horizon | Recorded MAE | Audit MAE | MAE Diff | RMSE Diff | SHA-256 OK | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `xgboost` | 15m | 2.9494 | 2.9494 | 0.00000 | 0.00000 | Yes | **PASS** |
| `hist_gradient_boosting` | 15m | 2.9816 | 2.9816 | 0.00000 | 0.00000 | Yes | **PASS** |
| `random_forest` | 15m | 3.0244 | 3.0245 | 0.00010 | 0.00100 | Yes | PASS* |
| `linear_regression` | 15m | 3.2585 | 3.2585 | 0.00000 | 0.00000 | Yes | **PASS** |
| `persistence` | 15m | 3.3700 | 3.3700 | 0.00000 | 0.00000 | Yes | **PASS** |
| `historical_average` | 15m | 4.9493 | 4.9493 | 0.00000 | 0.00000 | Yes | **PASS** |
| `xgboost` | 30m | 3.5221 | 3.5221 | 0.00000 | 0.00000 | Yes | **PASS** |
| `hist_gradient_boosting` | 30m | 3.5967 | 3.5967 | 0.00000 | 0.00000 | Yes | **PASS** |
| `random_forest` | 30m | 3.6264 | 3.6297 | **0.00330** | **0.01480** | Yes | **FAIL** |
| `persistence` | 30m | 4.0371 | 4.0371 | 0.00000 | 0.00000 | Yes | **PASS** |
| `linear_regression` | 30m | 4.0736 | 4.0736 | 0.00000 | 0.00000 | Yes | **PASS** |
| `historical_average` | 30m | 5.4661 | 5.4661 | 0.00000 | 0.00000 | Yes | **PASS** |
| `xgboost` | 60m | 4.1258 | 4.1258 | 0.00000 | 0.00000 | Yes | **PASS** |
| `random_forest` | 60m | 4.2313 | 4.2342 | **0.00290** | **0.00790** | Yes | **FAIL** |
| `hist_gradient_boosting` | 60m | 4.2819 | 4.2819 | 0.00000 | 0.00000 | Yes | **PASS** |
| `historical_average` | 60m | 4.9416 | 4.9416 | 0.00000 | 0.00000 | Yes | **PASS** |
| `persistence` | 60m | 5.0920 | 5.0920 | 0.00000 | 0.00000 | Yes | **PASS** |
| `linear_regression` | 60m | 5.2894 | 5.2894 | 0.00000 | 0.00000 | Yes | **PASS** |

## 3. Phase 4 Checkpoint Audit (All 3 Frozen Checkpoints)

Reloaded via `load_checkpoint()` (SHA-256 verified, `torch.load(..., weights_only=True)`) and evaluated on the exact Phase 4 validation slice (`stride=3`, device `mps`).

| Model | Seed | Horizon | Recorded MAE | Audit MAE | Diff | SHA-256 OK | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `lstm` | 2024 | 15m | 3.0781 | 3.0781 | 0.00000 | Yes | **PASS** |
| `lstm` | 2024 | 30m | 3.7050 | 3.7050 | 0.00000 | Yes | **PASS** |
| `lstm` | 2024 | 60m | 4.7000 | 4.7000 | 0.00000 | Yes | **PASS** |
| `gru` | 42 | 15m | 3.1298 | 3.1298 | 0.00000 | Yes | **PASS** |
| `gru` | 42 | 30m | 3.7670 | 3.7670 | 0.00000 | Yes | **PASS** |
| `gru` | 42 | 60m | 4.8409 | 4.8409 | 0.00000 | Yes | **PASS** |
| `graph_temporal` | 2024 | 15m | 3.0628 | 3.0628 | 0.00000 | Yes | **PASS** |
| `graph_temporal` | 2024 | 30m | 3.6249 | 3.6249 | 0.00000 | Yes | **PASS** |
| `graph_temporal` | 2024 | 60m | 4.5351 | 4.5351 | 0.00000 | Yes | **PASS** |

## 4. Audit Finding / Bug Identified

- **Affected model:** **`random_forest` only** (all 15 other Phase 3 artifacts and all 3 Phase 4 checkpoints reproduced with `diff = 0.00000`).
- **Root cause:** `src/models/artifacts/model_registry.py` serialized only `model_obj.estimator` (the raw `RandomForestRegressor`) without saving `model_obj.feature_medians` (fitted on training inputs inside `RandomForestModel`). Consequently, when reloaded during Phase 3 test evaluation and this audit, `NaN` input values were imputed using `np.nanmedian(X_eval)` instead of the saved training medians.
- **Impact:** Small numerical drift on `random_forest` (`30m RMSE diff = 0.01480`, `60m RMSE diff = 0.00790`). **Zero impact** on `xgboost`, `hist_gradient_boosting`, `linear_regression`, `persistence`, `historical_average`, `lstm`, `gru`, or `graph_temporal`.
- **No Phase 3/4 artifacts were modified.** Per Checkpoint 1 rules, this is reported before proceeding.
- **Proposed fix for Phase 5:** Save `feature_medians` in the metadata JSON for any newly saved Phase 5 `random_forest` artifacts (never overwriting Phase 3 artifacts), and use **only** those training medians at inference time.
