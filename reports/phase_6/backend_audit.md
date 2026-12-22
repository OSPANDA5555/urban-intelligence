# Phase 6 Backend & Previous-Phase Gate Audit

Generated before writing any backend or API code.

## 1. Previous-Phase Gate Verification

- **Git state:** Clean working tree on `main`, synced with `origin/main` (`966fd44`).
- **Tests:** Run as three separate `pytest` invocations (due to the documented macOS dual-`libomp` deadlock between `xgboost` and `torch`):
  - Phases 1–3: **`53 passed in 3.41s`**
  - Phase 4: **`14 passed in 2.17s`**
  - Phase 5: **`10 passed in 1.10s`**
  - Combined total: **`77 passed, 0 failed`**
- **Phase 5 test gate:** Confirmed complete — `reports/phase_5/frozen_selection.json` exists and passes canonical SHA-256 verification (`6cfce491965bced867ada65973ff296b293f532b7696bf117e26974d400d277b`), and `reports/phase_5/test_results.json` is present.
- **Phase 2 artifacts:** Verified `manifest.json`, `scaler.json`, `sensor_ids.json` (`207` sensors), sampling interval **`5.0` minutes**, `observed_mask_*.npy`, `targets_raw_*.npy`, and pickle-free `<U19` `timestamps.npy`.

## 2. Selected Production Models (From Phase 5 Frozen Selection)

Mechanical selection winner across all 3 horizons: **`xgboost_p5`** (`version: phase5-opt-v1`, native XGBoost JSON, no PyTorch / no adjacency dependency at serving time).

| Horizon | Steps | Model | Artifact SHA-256 | Features | Pred Shape | Smoke Load |
| ---: | ---: | :--- | :--- | ---: | :--- | :---: |
| 15 min | 3 | `xgboost_p5` | `514e48e028ec313641120a615808a84cd57f19421516ceaadd83e64005a5bd5f` | 23 | `(1,)` | **PASS** |
| 30 min | 6 | `xgboost_p5` | `94d59bebd9863c051ba5510b7bcb557844d6a562f5f30abfec5e7a5d97bc2878` | 23 | `(1,)` | **PASS** |
| 60 min | 12 | `xgboost_p5` | `577ade68837285e60fa2bceebabd45690993c9abdcbf5d5b65f1f9e5f10f2da0` | 23 | `(1,)` | **PASS** |

- **No dual-`libomp` risk in serving:** Because `xgboost_p5` does not import `torch`, the FastAPI server avoids the macOS OpenMP deadlock completely.
- **Conformal intervals available:** Phase 5 validated symmetric split conformal radii on validation (`80%` → `79.69% / 80.08% / 80.82%`; `90%` → `89.81% / 89.86% / 90.38%`), stored in `reports/phase_5/ml_validation_summary.json`.

## 3. Required Feature Order (Exact Match, 23 Features)

```text
0:  speed_t             12: roll_min_60m
1:  lag_1               13: roll_max_60m
2:  lag_2               14: sin_time_of_day
3:  lag_3               15: cos_time_of_day
4:  lag_6               16: sin_dow
5:  lag_12              17: cos_dow
6:  roll_mean_15m       18: is_weekend
7:  roll_std_15m        19: is_peak_hour
8:  roll_min_15m        20: latest_observed
9:  roll_max_15m        21: sensor_train_mean
10: roll_mean_60m       22: sensor_train_std
11: roll_std_60m
```

- **Input shape to model:** `(batch, 23)` `float32` (in **original speed units** — `xgboost_p5` was trained on inverse-scaled original speeds from Phase 2 `scaler.json`).
- **Output shape from model:** `(batch,)` `float32` (in **original speed units**).
- **Units note:** HDF5 metadata does not embed explicit unit strings; DCRNN documentation describes highway speeds (commonly mph, **unverified** inside raw file).

## 4. Compatibility Finding (Window Length Detail)

- Because `xgboost_p5` uses **`lag_12`** (12 intervals prior to anchor `t`), a single prediction request needs **13 consecutive 5-minute observations** (`[t - 12, ..., t]`), ending at `as_of = t` (spanning 60 minutes of prior history inclusive).
- This is strictly more accurate than sending 12 steps (which would leave `lag_12` undefined).

## 5. Proposed API Input Contract (Section 2)

1. **Raw inputs only:** Clients send `sensor_id`, `timestamps` (ISO-8601), and `speeds` (raw numbers or `null`). The server computes all 23 features using the existing Phase 2 temporal/causal utilities.
2. **Exact window length:** **`13`** observations (`[as_of - 60 min, ..., as_of]`), strictly increasing and spaced exactly **`5` minutes** apart.
3. **Forecast timestamp:** `as_of + horizon` (e.g., `+15m`, `+30m`, `+60m`). Timezone is **naive/assumed local time (unverified from Phase 2)**.
4. **Sensor allowlist:** `sensor_id` must exist in the `207` METR-LA training sensors (`sensor_ids.json`). Unknown sensor IDs are rejected (`422` / `404`).
5. **Single-sensor serving supported:** Because `xgboost_p5` is a shared per-sensor tabular model (not the graph model), single-sensor `POST /api/v1/predict`, `POST /api/v1/predict/multiple`, and `POST /api/v1/predict/batch` are genuinely supported.
6. **Missing values (`null`):** Sent as JSON `null`, converted to `NaN` + `observed_mask`, and passed through Phase 2 causal forward-fill (`max_ffill_gap=6`).
7. **Zero & negative speeds rejected:** Returns `422` instructing the client to send `null` for missing readings (since raw METR-LA encoded missingness as `0.0`).
8. **Max missing fraction:** Configurable (default `0.50`); windows exceeding it are rejected (`422`).
9. **No NaN/Infinity:** Rejected strictly by Pydantic (`allow_inf_nan=False`).
10. **Strict schema:** `extra="forbid"`, bounded list lengths, bounded request body size, optional API key via env var using `secrets.compare_digest` (off by default for local dev), bind `127.0.0.1`.
