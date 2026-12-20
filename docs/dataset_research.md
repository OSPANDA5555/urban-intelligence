# Dataset Research & Verification Notes (METR-LA and PEMS-BAY)

Initial reference: [liyaguang/DCRNN](https://github.com/liyaguang/DCRNN) (Li et al., *Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting*, ICLR 2018, [arXiv:1707.01926](https://arxiv.org/abs/1707.01926)).

> **Verification Policy:** Statistics below were verified directly against the local raw HDF5 files (`data/raw/metr-la.h5` and `data/raw/pems-bay.h5`) in `notebooks/01_eda.ipynb`. Items that could not be verified from the files or upstream repository are marked **unclear** or **unverified**.

## Verified Dataset Comparison

| Property | METR-LA | PEMS-BAY |
| :--- | :--- | :--- |
| Filename | `metr-la.h5` (57,038,056 bytes) | `pems-bay.h5` (135,930,936 bytes) |
| Format | Legacy HDF5 (`pandas 0.15.2`, `pandas_type: b'frame'`) | Legacy HDF5 (`pandas 0.15.2`, `pandas_type: b'frame'`) |
| HDF5 key | `/df` | `/speed` |
| Shape `(rows, cols)` | `(34272, 207)` | `(52116, 325)` |
| Data type | `float64` across all 207 columns | `float64` across all 325 columns |
| Measurements present | Single numeric matrix per sensor (DCRNN README describes speed; units not embedded in HDF5 metadata — **unverified** inside file) | Single numeric matrix per sensor (HDF5 key is `/speed`; units not embedded in HDF5 metadata — **unverified** inside file) |
| Sampling interval | 5 minutes (`00:05:00`, all 34,271 intervals uniform; 0 gaps) | 5 minutes (`00:05:00`, 52,114 intervals; **1 gap of `01:05:00`**, 12 missing slots) |
| Temporal coverage (actual) | `2012-03-01 00:00:00` → `2012-06-27 23:55:00` | `2017-01-01 00:00:00` → `2017-06-30 23:55:00` |
| Duplicate timestamps | `0` | `0` |
| `NaN` values | `0` (`0.0%`) | `0` (`0.0%`) |
| `0.0` values | `575,302` (`8.1094%` of 7,094,304 readings; 207/207 sensors affected, max `20.10%` on sensor `718076`) | `521` (`0.0031%` of 16,937,700 readings; 270/325 sensors affected, max `0.01%`) |
| Negative values | `0` | `0` |
| Value range (non-zero) | `0.33` to `70.00` (mean `58.46`, median `63.22`) | `3.00` to `85.10` (mean `62.62`, median `65.30`) |

> **Note on temporal coverage discrepancies:** Some secondary web summaries report METR-LA ending on June 30, 2012 and PEMS-BAY ending on May 31, 2017. Direct inspection of the downloaded DCRNN files shows `2012-06-27 23:55:00` for METR-LA and `2017-06-30 23:55:00` for PEMS-BAY.

## Sensor Metadata & Adjacency Files

Stored unchanged under `data/raw/sensor_graph/` from `https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/`:

- **METR-LA:** `graph_sensor_ids.txt`, `graph_sensor_locations.csv`, `distances_la_2012.csv`, `adj_mx.pkl` (**stored only, never unpickled**)
- **PEMS-BAY:** `graph_sensor_locations_bay.csv`, `distances_bay_2017.csv`, `adj_mx_bay.pkl` (**stored only, never unpickled**)

Locally generated SHA-256 digests for all 9 raw files are recorded in [`docs/checksums.md`](checksums.md).

## Source & Licensing Information

- **DCRNN Repository Code License:** **MIT License** (verified from `https://raw.githubusercontent.com/liyaguang/DCRNN/master/LICENSE`, Copyright (c) 2017 Yaguang Li).
- **METR-LA Traffic Data License:** **unclear**. No separate data license file was found in the DCRNN repository.
- **PEMS-BAY Traffic Data License:** **unclear**. Data originates from California Department of Transportation (Caltrans) PeMS, and no separate data license file was found in the DCRNN repository.
- **Commercial / Redistribution Rights:** **unclear**. Treat both datasets as research benchmarks until upstream agency terms are explicitly confirmed.

## Known Limitations

- **Legacy HDF5 format compatibility:** Files were saved with `pandas 0.15.2` (`pandas_type` stored as raw `bytes`), causing `pd.read_hdf` in `pandas 3.1.2` to raise `TypeError: a bytes-like object is required, not 'str'`. `src/data/loader.py` handles this with a read-only PyTables fallback without altering raw files.
- **Historical snapshots:** Data is from 2012 (METR-LA) and 2017 (PEMS-BAY).
- **Single measurement per sensor:** No traffic flow/volume, occupancy, weather, incident, or holiday annotations are present in the `.h5` files.
- **Zero-encoding ambiguity:** `0` NaNs appear in both files, but METR-LA has `8.1094%` zeros (likely sensor outages/missing readings), which substantially shifts the mean (`53.72` with zeros vs `58.46` without zeros).
- **Hard ceiling in METR-LA:** Maximum value is capped at `70.00`.
- **Single timestamp gap in PEMS-BAY:** One `01:05:00` interval gap reduces the actual row count from 52,128 expected 5-minute slots to 52,116.
- **No official checksums:** Upstream DCRNN does not publish official SHA-256 digests.
