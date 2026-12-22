# Phase 8 — Stage 3 Anomaly Detection Report

## Methodology
- **Module:** `src/analytics/anomaly_detection.py`
- **Baseline:** Per `(sensor_id, day_of_week, hour)` **median and MAD** computed from **observed TRAINING split readings only** (`targets_raw_train.npy` + `observed_mask_train.npy`). Never touches validation or test splits for baseline fitting.
- **Scale floor:** `denom = max(1.4826 * MAD, 2.0)` to prevent division-by-zero on low-variance free-flow hours.
- **Alert-flood controls:** `mad_z_threshold = 3.5`, `min_duration_steps = 2`, `cooldown_steps = 6`.
- **Two strictly separated categories:**
  1. `traffic_speed_drop` — wording: *"Unusual speed drop relative to typical for this time"* (never "accident" or invented causes).
  2. `sensor_quality` — flat-lined readings (`flatline_steps = 6` identical consecutive steps) or implausible speed readings (`< 0` or `> 120`).

## Validation Replay Scan Results (30 Steps, 207 Sensors)
- **Total detected:** `87` (`87` `traffic_speed_drop`, `0` `sensor_quality`)
- **Alert rate:** `4.03` alerts per sensor per day
- **Ground-truth labels:** **None available** — precision, recall, and false-positive rates are **not** claimed.

### Sample Alerts
| Sensor | Type | Severity | Observed | Baseline | z-score | Message |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `717492` | `traffic_speed_drop` | `high` | `9.88` | `60.44` | `-10.91` | Unusual speed drop relative to typical for this time |
| `717576` | `traffic_speed_drop` | `high` | `35.22` | `62.94` | `-5.47` | Unusual speed drop relative to typical for this time |
| `718141` | `traffic_speed_drop` | `high` | `18.00` | `66.75` | `-24.38` | Unusual speed drop relative to typical for this time |
| `717572` | `traffic_speed_drop` | `high` | `15.25` | `62.71` | `-20.22` | Unusual speed drop relative to typical for this time |
| `759772` | `traffic_speed_drop` | `high` | `28.11` | `55.38` | `-7.08` | Unusual speed drop relative to typical for this time |
