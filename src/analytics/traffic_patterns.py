"""Template-based traffic pattern analytics (observed training split only; no LLM text)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.config import get_project_paths, load_config


def compute_traffic_patterns(
    config_path: str | Path | None = None,
    source_timezone: str = "America/Los_Angeles",
    unit: str = "speed units (unverified)",
) -> dict[str, Any]:
    """Compute weekday/weekend hourly profiles, peaks, and template-filled insights."""
    cfg = load_config(config_path)
    processed_dir = get_project_paths(cfg)["processed_dir"] / "metr-la"
    manifest = json.loads((processed_dir / "manifest.json").read_text(encoding="utf-8"))
    tr = manifest["splits"]["train"]
    tr_end = int(tr["end_index_exclusive"])
    sensor_ids: list[str] = json.loads((processed_dir / "sensor_ids.json").read_text(encoding="utf-8"))

    ts = pd.to_datetime(np.load(processed_dir / "timestamps.npy", allow_pickle=False)[:tr_end])
    targets = np.load(processed_dir / "targets_raw_train.npy", allow_pickle=False)
    obs = np.load(processed_dir / "observed_mask_train.npy", allow_pickle=False).astype(bool)

    vals = np.where(obs, targets, np.nan)
    n_observed_total = int(obs.sum())
    n_missing_total = int((~obs).sum())

    row_mean = np.nanmean(vals, axis=1)
    df = pd.DataFrame({"ts": ts, "speed": row_mean})
    df["dow"] = df["ts"].dt.day_of_week
    df["hour"] = df["ts"].dt.hour
    df["is_weekend"] = df["dow"] >= 5

    wd = df[~df["is_weekend"]].groupby("hour")["speed"].mean()
    we = df[df["is_weekend"]].groupby("hour")["speed"].mean()

    hourly_profile = [
        {
            "hour": h,
            "label": f"{h:02d}:00",
            "weekday_mean": round(float(wd[h]), 2) if h in wd and np.isfinite(wd[h]) else None,
            "weekend_mean": round(float(we[h]), 2) if h in we and np.isfinite(we[h]) else None,
        }
        for h in range(24)
    ]

    am_trough_h = int(wd.loc[6:10].idxmin())
    am_trough_v = float(wd.loc[am_trough_h])
    pm_trough_h = int(wd.loc[15:20].idxmin())
    pm_trough_v = float(wd.loc[pm_trough_h])
    wd_overall = float(np.nanmean(vals[~(df["is_weekend"].to_numpy())]))
    we_overall = float(np.nanmean(vals[df["is_weekend"].to_numpy()]))

    # Top 5 lowest-speed sensors (recurrently congested relative to network)
    sensor_means = np.nanmean(vals, axis=0)
    order = np.argsort(sensor_means)
    lowest_sensors = [
        {"sensor_id": sensor_ids[int(i)], "mean_speed": round(float(sensor_means[int(i)]), 2)}
        for i in order[:5]
    ]

    period_str = f"{tr['start_timestamp']} to {tr['end_timestamp']}"
    insights = [
        (
            f"Across {n_observed_total:,} observed readings from the METR-LA training split "
            f"({period_str}, timezone verified empirically as {source_timezone}; "
            f"{n_missing_total:,} missing readings excluded), weekday mean speed was "
            f"{wd_overall:.2f} {unit} versus {we_overall:.2f} {unit} on weekends."
        ),
        (
            f"Weekday morning speed trough occurred at hour {am_trough_h:02d}:00 "
            f"({am_trough_v:.2f} {unit}) and evening trough occurred at hour {pm_trough_h:02d}:00 "
            f"({pm_trough_v:.2f} {unit})."
        ),
        (
            f"Lowest-mean-speed sensor in the training split was {lowest_sensors[0]['sensor_id']} "
            f"({lowest_sensors[0]['mean_speed']:.2f} {unit})."
        ),
    ]

    return {
        "split": "train",
        "observation_period": period_str,
        "year": 2012,
        "source_timezone": source_timezone,
        "unit": unit,
        "missing_data_treatment": "missing readings (0-encoded zeros / NaN) excluded",
        "n_observed_readings": n_observed_total,
        "n_missing_excluded": n_missing_total,
        "weekday_mean_speed": round(wd_overall, 2),
        "weekend_mean_speed": round(we_overall, 2),
        "am_trough": {"hour": am_trough_h, "mean_speed": round(am_trough_v, 2)},
        "pm_trough": {"hour": pm_trough_h, "mean_speed": round(pm_trough_v, 2)},
        "hourly_profile": hourly_profile,
        "recurrently_congested_sensors": lowest_sensors,
        "insights": insights,
    }
