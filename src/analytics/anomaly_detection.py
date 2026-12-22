"""Interpretable anomaly detection for traffic speeds and sensor quality.

Baselines (median and MAD per sensor x day-of-week x hour) are computed from
the TRAINING split ONLY. Never touches the test split.
Traffic anomalies and sensor-quality anomalies are kept strictly separate.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.storage.repositories import TrafficRepository
from src.utils.config import get_project_paths, load_config


def compute_training_baselines(
    config_path: str | Path | None = None,
) -> tuple[dict[tuple[str, int, int], tuple[float, float]], list[str]]:
    """Compute per-(sensor_id, dow, hour) (median, mad) from observed TRAINING data only."""
    cfg = load_config(config_path)
    processed_dir = get_project_paths(cfg)["processed_dir"] / "metr-la"
    manifest = json.loads((processed_dir / "manifest.json").read_text(encoding="utf-8"))
    tr_end = int(manifest["splits"]["train"]["end_index_exclusive"])
    sensor_ids: list[str] = json.loads((processed_dir / "sensor_ids.json").read_text(encoding="utf-8"))

    ts = pd.to_datetime(np.load(processed_dir / "timestamps.npy", allow_pickle=False)[:tr_end])
    targets = np.load(processed_dir / "targets_raw_train.npy", allow_pickle=False)
    obs = np.load(processed_dir / "observed_mask_train.npy", allow_pickle=False).astype(bool)

    dows = ts.day_of_week.to_numpy()
    hours = ts.hour.to_numpy()
    baselines: dict[tuple[str, int, int], tuple[float, float]] = {}

    for col_idx, sid in enumerate(sensor_ids):
        vals = targets[:, col_idx]
        mask = obs[:, col_idx]
        for dow in range(7):
            dm = dows == dow
            for hour in range(24):
                m = dm & (hours == hour) & mask
                if int(m.sum()) < 5:
                    continue
                sample = vals[m]
                med = float(np.median(sample))
                mad = float(np.median(np.abs(sample - med)))
                baselines[(sid, dow, hour)] = (med, mad)
    return baselines, sensor_ids


def detect_anomalies_in_series(
    mode: str,
    source: str,
    sensor_id: str,
    rows: list[dict[str, Any]],
    baselines: dict[tuple[str, int, int], tuple[float, float]],
    mad_z_threshold: float = 3.5,
    min_duration_steps: int = 2,
    cooldown_steps: int = 6,
    flatline_steps: int = 6,
    min_plausible: float = 0.0,
    max_plausible: float = 120.0,
) -> list[dict[str, Any]]:
    """Detect traffic speed drops and sensor-quality anomalies for one sensor series."""
    anomalies: list[dict[str, Any]] = []
    if not rows:
        return anomalies

    # 1. Traffic anomaly: unusual speed drop relative to typical for this time (median/MAD).
    drop_run: list[dict[str, Any]] = []
    cooldown_until = -1
    for i, r in enumerate(rows):
        if not r["observed"] or r["speed"] is None:
            drop_run = []
            continue
        dt_local = pd.to_datetime(r["local_timestamp"])
        key = (sensor_id, int(dt_local.day_of_week), int(dt_local.hour))
        base = baselines.get(key)
        if base is None:
            drop_run = []
            continue
        med, mad = base
        denom = max(1.4826 * mad, 2.0)  # floor prevents division by zero on flat free-flow hours
        z = (float(r["speed"]) - med) / denom
        if z <= -mad_z_threshold and i > cooldown_until:
            drop_run.append({**r, "_med": med, "_mad": mad, "_z": z})
        else:
            if len(drop_run) >= min_duration_steps:
                worst = min(drop_run, key=lambda x: x["_z"])
                anomalies.append(
                    {
                        "mode": mode,
                        "source": source,
                        "sensor_id": sensor_id,
                        "anomaly_type": "traffic_speed_drop",
                        "severity": "high" if worst["_z"] <= -5.0 else "moderate",
                        "message": "Unusual speed drop relative to typical for this time",
                        "start_utc": drop_run[0]["timestamp_utc"],
                        "end_utc": drop_run[-1]["timestamp_utc"],
                        "observed_speed": round(float(worst["speed"]), 2),
                        "baseline_speed": round(float(worst["_med"]), 2),
                        "score": round(float(worst["_z"]), 2),
                        "supporting": {
                            "duration_steps": len(drop_run),
                            "baseline_method": "training_split_median_mad",
                            "threshold_z": -mad_z_threshold,
                            "local_start": drop_run[0]["local_timestamp"],
                            "local_end": drop_run[-1]["local_timestamp"],
                        },
                    }
                )
                cooldown_until = i + cooldown_steps
            drop_run = []
    if len(drop_run) >= min_duration_steps:
        worst = min(drop_run, key=lambda x: x["_z"])
        anomalies.append(
            {
                "mode": mode,
                "source": source,
                "sensor_id": sensor_id,
                "anomaly_type": "traffic_speed_drop",
                "severity": "high" if worst["_z"] <= -5.0 else "moderate",
                "message": "Unusual speed drop relative to typical for this time",
                "start_utc": drop_run[0]["timestamp_utc"],
                "end_utc": drop_run[-1]["timestamp_utc"],
                "observed_speed": round(float(worst["speed"]), 2),
                "baseline_speed": round(float(worst["_med"]), 2),
                "score": round(float(worst["_z"]), 2),
                "supporting": {
                    "duration_steps": len(drop_run),
                    "baseline_method": "training_split_median_mad",
                    "threshold_z": -mad_z_threshold,
                    "local_start": drop_run[0]["local_timestamp"],
                    "local_end": drop_run[-1]["local_timestamp"],
                },
            }
        )

    # 2. Sensor-quality anomalies (kept strictly separate from traffic anomalies).
    flat_run: list[dict[str, Any]] = []
    for r in rows:
        if not r["observed"] or r["speed"] is None:
            flat_run = []
            continue
        spd = float(r["speed"])
        if spd < min_plausible or spd > max_plausible:
            anomalies.append(
                {
                    "mode": mode,
                    "source": source,
                    "sensor_id": sensor_id,
                    "anomaly_type": "sensor_quality",
                    "severity": "high",
                    "message": "Implausible sensor speed reading outside configured bounds",
                    "start_utc": r["timestamp_utc"],
                    "end_utc": r["timestamp_utc"],
                    "observed_speed": round(spd, 2),
                    "baseline_speed": None,
                    "score": None,
                    "supporting": {"kind": "implausible_range", "bounds": [min_plausible, max_plausible]},
                }
            )
        if not flat_run or abs(float(flat_run[-1]["speed"]) - spd) < 1e-6:
            flat_run.append(r)
        else:
            if len(flat_run) >= flatline_steps:
                anomalies.append(
                    {
                        "mode": mode,
                        "source": source,
                        "sensor_id": sensor_id,
                        "anomaly_type": "sensor_quality",
                        "severity": "moderate",
                        "message": f"Flat-lined sensor reading ({len(flat_run)} identical steps)",
                        "start_utc": flat_run[0]["timestamp_utc"],
                        "end_utc": flat_run[-1]["timestamp_utc"],
                        "observed_speed": round(float(flat_run[0]["speed"]), 2),
                        "baseline_speed": None,
                        "score": float(len(flat_run)),
                        "supporting": {"kind": "flatline", "duration_steps": len(flat_run)},
                    }
                )
            flat_run = [r]
    if len(flat_run) >= flatline_steps:
        anomalies.append(
            {
                "mode": mode,
                "source": source,
                "sensor_id": sensor_id,
                "anomaly_type": "sensor_quality",
                "severity": "moderate",
                "message": f"Flat-lined sensor reading ({len(flat_run)} identical steps)",
                "start_utc": flat_run[0]["timestamp_utc"],
                "end_utc": flat_run[-1]["timestamp_utc"],
                "observed_speed": round(float(flat_run[0]["speed"]), 2),
                "baseline_speed": None,
                "score": float(len(flat_run)),
                "supporting": {"kind": "flatline", "duration_steps": len(flat_run)},
            }
        )
    return anomalies


def run_anomaly_scan(
    repo: TrafficRepository,
    mode: str,
    source: str,
    ing_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Scan all stored observations for (mode, source) and persist detected anomalies."""
    a_cfg = ing_cfg["anomaly_detection"]
    baselines, sensor_ids = compute_training_baselines()
    all_anomalies: list[dict[str, Any]] = []
    total_obs = 0
    for sid in sensor_ids:
        rows = repo.get_history(mode, source, sensor_id=sid, limit=10000)
        total_obs += len(rows)
        all_anomalies.extend(
            detect_anomalies_in_series(
                mode=mode,
                source=source,
                sensor_id=sid,
                rows=rows,
                baselines=baselines,
                mad_z_threshold=float(a_cfg["mad_z_threshold"]),
                min_duration_steps=int(a_cfg["min_duration_steps"]),
                cooldown_steps=int(a_cfg["cooldown_steps"]),
                flatline_steps=int(a_cfg["flatline_steps"]),
                min_plausible=float(a_cfg["min_plausible_speed"]),
                max_plausible=float(a_cfg["max_plausible_speed"]),
            )
        )
    inserted = repo.insert_anomalies(all_anomalies)
    n_sensors = max(len(sensor_ids), 1)
    n_days = max((total_obs / n_sensors) / 288.0, 1e-6)
    traffic_count = sum(1 for a in all_anomalies if a["anomaly_type"] == "traffic_speed_drop")
    quality_count = sum(1 for a in all_anomalies if a["anomaly_type"] == "sensor_quality")
    return {
        "mode": mode,
        "source": source,
        "total_detected": len(all_anomalies),
        "inserted_new": inserted,
        "traffic_speed_drop_count": traffic_count,
        "sensor_quality_count": quality_count,
        "alerts_per_sensor_per_day": round(len(all_anomalies) / (n_sensors * n_days), 2),
        "note": "No ground-truth incident labels exist; precision/recall/FPR are not reported.",
    }
