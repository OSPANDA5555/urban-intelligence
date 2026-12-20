# Dataset Research & Licensing Notes (METR-LA and PEMS-BAY)

Initial reference: [liyaguang/DCRNN](https://github.com/liyaguang/DCRNN) (Li et al., *Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting*, ICLR 2018, [arXiv:1707.01926](https://arxiv.org/abs/1707.01926)).

> **Verification Policy:** Only facts confirmed directly from the DCRNN repository or downloaded files are listed as verified. Anything that has not yet been inspected directly in the raw `.h5` files or verified with the originating agency is marked **unverified** or **unclear**.

## Summary Comparison

| Property | METR-LA | PEMS-BAY |
| :--- | :--- | :--- |
| Expected filename | `metr-la.h5` (verified in DCRNN README) | `pems-bay.h5` (verified in DCRNN README) |
| Format | HDF5 storing a `pandas.DataFrame` (verified in DCRNN README) | HDF5 storing a `pandas.DataFrame` (verified in DCRNN README) |
| Number of sensors | 207 (per DCRNN paper / widely cited; **unverified** against local `.h5` until downloaded) | 325 (per DCRNN paper / widely cited; **unverified** against local `.h5` until downloaded) |
| Measurements in file | Speed readings shown in DCRNN README example; exact units & presence of other columns **unverified** until `.h5` is inspected | Speed readings shown in DCRNN README example; exact units & presence of other columns **unverified** until `.h5` is inspected |
| Sampling interval | 5-minute intervals shown in DCRNN README example; **unverified** against local `.h5` until downloaded | 5-minute intervals shown in DCRNN README example; **unverified** against local `.h5` until downloaded |
| Missing values (NaN vs 0) | **unverified** (requires inspecting local `.h5`) | **unverified** (requires inspecting local `.h5`) |
| Temporal coverage | Reported as Mar 1, 2012 – Jun 30, 2012; **unverified** against local `.h5` until downloaded | Reported as Jan 1, 2017 – May 31, 2017; **unverified** against local `.h5` until downloaded |
| Primary download source | [Google Drive folder](https://drive.google.com/open?id=10FOTa6HXPqX8Pf5WRoRwcFnW9BrNZEIX) or Baidu Yun (per DCRNN README) | [Google Drive folder](https://drive.google.com/open?id=10FOTa6HXPqX8Pf5WRoRwcFnW9BrNZEIX) or Baidu Yun (per DCRNN README) |

## Sensor Metadata & Adjacency Files

Available directly from `https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/`:

- **METR-LA:**
  - `graph_sensor_ids.txt`
  - `graph_sensor_locations.csv`
  - `distances_la_2012.csv`
  - `adj_mx.pkl` (stored only — **never unpickled in Phase 1**)
- **PEMS-BAY:**
  - `graph_sensor_locations_bay.csv`
  - `distances_bay_2017.csv`
  - `adj_mx_bay.pkl` (stored only — **never unpickled in Phase 1**)

Note: Per the DCRNN README, these sensor graph files are stored for reference only in Phase 1 and are not processed or unpickled.

## Source & Licensing Information

- **DCRNN Repository Code License:** **MIT License** (verified from `https://raw.githubusercontent.com/liyaguang/DCRNN/master/LICENSE`, Copyright (c) 2017 Yaguang Li).
- **METR-LA Traffic Data License:** **unclear**. The data originates from loop detectors in Los Angeles County (Los Angeles Metropolitan Transportation Authority / regional traffic monitoring), and no separate data license file was found in the DCRNN repository.
- **PEMS-BAY Traffic Data License:** **unclear**. The data originates from the California Department of Transportation (Caltrans) Performance Measurement System (PeMS), and no separate data license file was found in the DCRNN repository.
- **Commercial / Redistribution Rights:** **unclear**. Treat both datasets as academic/research benchmark data until upstream agency terms are explicitly verified.

## Known Dataset Limitations (Preliminary)

- **Historical snapshots:** Both datasets are historical (2012 for METR-LA, 2017 for PEMS-BAY) and may not reflect current traffic patterns, road geometry, or post-2020 mobility shifts.
- **Sensor coverage:** Highway loop detectors only; arterial streets, intersections, transit, weather, and incidents are not documented as present in the raw `.h5` files (**unverified** until files are inspected).
- **Zero/missing reading ambiguity:** Traffic sensor datasets commonly encode outages or missing intervals as `0.0`, which can be confused with stationary traffic. This must be verified once the files are acquired.
- **No official checksums:** The DCRNN repository does not publish SHA-256 digests for `metr-la.h5` or `pems-bay.h5`.

## Manual Download Instructions (If Automated Download Is Blocked)

Because the DCRNN README links to a **Google Drive folder** (which requires a browser to select and download files), place the files manually as follows:

1. Open: `https://drive.google.com/open?id=10FOTa6HXPqX8Pf5WRoRwcFnW9BrNZEIX`
2. Download:
   - `metr-la.h5`
   - `pems-bay.h5`
3. Place both files in:
   `data/raw/` (full path in this project: `urban-intelligence/data/raw/metr-la.h5` and `urban-intelligence/data/raw/pems-bay.h5`)
4. Re-run `python main.py acquire` to validate the HDF5 files and record their locally generated SHA-256 checksums in `docs/checksums.md`.
