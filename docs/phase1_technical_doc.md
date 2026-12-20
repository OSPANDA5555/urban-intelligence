# Urban Intelligence — Phase 1 Technical Documentation

## 1. Project Objectives

**Urban Intelligence** is a machine-learning project focused on traffic forecasting using real spatio-temporal sensor data. Phase 1 establishes a reproducible engineering foundation before any modeling begins:

- Clean repository layout with git version control and ignored data/environment directories.
- Centralized YAML configuration (`configs/config.yaml`) so no module hardcodes file paths.
- Reproducible Python 3.11 environment pinned in `requirements.txt`.
- Reusable, validated data acquisition and safe loading utilities that keep raw data unchanged and avoid unpickling untrusted `.pkl` files.
- Executed exploratory data analysis (`notebooks/01_eda.ipynb`) documenting real dataset structure, missing/zero values, distributions, and temporal patterns.
- Automated unit tests that pass on a clean checkout without requiring the real datasets.

## 2. Dataset Selection

Two standard academic traffic-forecasting benchmarks were selected from the [liyaguang/DCRNN](https://github.com/liyaguang/DCRNN) repository:

- **METR-LA** (`metr-la.h5`, key `/df`): 207 highway sensors in Los Angeles County, `34,272` timestamps at 5-minute intervals (`2012-03-01 00:00:00` to `2012-06-27 23:55:00`).
- **PEMS-BAY** (`pems-bay.h5`, key `/speed`): 325 highway sensors in the San Francisco Bay Area, `52,116` timestamps at 5-minute intervals (`2017-01-01 00:00:00` to `2017-06-30 23:55:00`).

Companion sensor metadata and adjacency files are stored under `data/raw/sensor_graph/` for future phases. None of those files are processed, and `.pkl` files are never unpickled in Phase 1.

Both datasets provide dense, multi-month 5-minute sensor networks that complement each other: METR-LA tests robustness to frequent zero-encoded outages (`8.1094%` zeros), while PEMS-BAY is larger, cleaner (`0.0031%` zeros), and exhibits a higher peak-to-off-peak contrast.

Licensing for the DCRNN code is **MIT License**; underlying traffic data licenses for both METR-LA and PEMS-BAY remain **unclear**.

## 3. Initial Architecture

```text
urban-intelligence/
├── configs/config.yaml       # Single source of truth for paths, keys, shapes, and URLs
├── data/
│   ├── raw/                  # Immutable raw .h5 files and sensor_graph/ (gitignored)
│   ├── processed/            # Reserved for future preprocessing outputs (gitignored)
│   └── external/             # Reserved for external contextual data (gitignored)
├── docs/
│   ├── checksums.md          # Locally generated SHA-256 digests (not official)
│   ├── dataset_research.md   # Verified metadata, discrepancies, and licensing notes
│   └── phase1_technical_doc.md
├── notebooks/
│   └── 01_eda.ipynb          # Executed EDA notebook with saved outputs and plots
├── src/
│   ├── utils/config.py       # YAML config loading, validation, and path resolution
│   ├── data/acquisition.py   # Atomic .part downloads, validation, and checksum report
│   ├── data/loader.py        # Safe HDF5 loading with legacy pandas 0.15.2 fallback
│   ├── preprocessing/        # Placeholder package for future phases
│   ├── features/             # Placeholder package for future phases
│   └── models/               # Placeholder package for future phases
├── tests/test_phase1.py      # Clean-checkout tests + skipif real-data checks
├── main.py                   # CLI entrypoint (`status` / `acquire`)
├── pyproject.toml            # pytest configuration (pythonpath)
└── requirements.txt          # Pinned Python 3.11 dependencies
```

### Legacy HDF5 Compatibility Layer

Because the upstream 2017 `.h5` files were written with `pandas 0.15.2` (storing `pandas_type` as raw `bytes`), `pandas.read_hdf` in `pandas 3.1.2` raises `TypeError: a bytes-like object is required, not 'str'`. Rather than mutating raw data files, `src/data/loader.py` implements `read_legacy_pandas_hdf5`, which opens the file read-only with PyTables (`tables`) and reconstructs the exact `DataFrame` from `axis0`, `axis1`, and `block0_values`.

## 4. Dataset Limitations

1. **Zero vs missing ambiguity:** Neither file contains `NaN`, yet METR-LA has `575,302` zeros (`8.1094%`) affecting every sensor (up to `20.10%` for sensor `718076`). PEMS-BAY has `521` zeros (`0.0031%`). Downstream training and evaluation must mask zeros carefully so outage artifacts do not bias loss or error metrics.
2. **Historical data:** Readings are from 2012 (METR-LA) and 2017 (PEMS-BAY) and may not generalize to modern traffic patterns.
3. **Single observed feature:** Only one matrix of sensor readings is present per `.h5` file. No exogenous features (weather, incidents, construction, flow, or occupancy) exist in these files, and units are not embedded inside the HDF5 metadata.
4. **METR-LA ceiling cap:** Sensor readings never exceed `70.00`, creating right-censoring during free-flow periods.
5. **PEMS-BAY timestamp gap:** There is one `01:05:00` interval gap (12 missing 5-minute slots: `52,116` actual vs `52,128` expected). Sequence window builders must avoid silently bridging this gap.
6. **Legacy storage format & no official checksums:** Old `pandas 0.15.2` HDF5 files require a compatibility fallback under `pandas 3.x`, and upstream DCRNN does not publish official SHA-256 digests.
7. **Unclear data licensing:** Underlying agency terms for commercial or redistributed use are **unclear**.

## 5. Future ML Development Strategy (Post-Phase 1)

*(Planned only — not implemented in Phase 1.)*

1. **Chronological Splitting & Leakage Prevention:** Split strictly by time (e.g., train / validation / test chronological blocks) so future traffic states never leak into training or normalization scalers.
2. **Mask-Aware Preprocessing:** Treat `0.0` readings explicitly (e.g., masking in loss/metrics and comparing imputation strategies) and handle the 12-slot gap in PEMS-BAY cleanly when constructing sliding windows.
3. **Baseline Models First:** Establish fast, interpretable non-deep-learning baselines (persistence / last-observation, historical average by day-of-week & time-of-day, and tabular regressors such as ridge/gradient boosting with lag and calendar features) evaluated with masked MAE, RMSE, and MAPE across 15-, 30-, and 60-minute horizons.
4. **Temporal & Spatio-Temporal Models:** Progress to sequence models and graph-based spatio-temporal architectures (using safely rebuilt adjacency matrices from the CSV distance files rather than untrusted `.pkl` files) only after baselines are benchmarked.
5. **Reproducible Experiment Tracking:** Log metrics, configurations, and model checkpoints per split and horizon so every improvement is measured objectively against baselines.
