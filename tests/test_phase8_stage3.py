"""Unit tests for Phase 8 Stage 3: anomaly detection and traffic patterns."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.analytics.anomaly_detection import detect_anomalies_in_series
from src.analytics.traffic_patterns import compute_traffic_patterns


def _obs(idx: int, speed: float | None, observed: bool = True) -> dict:
    minute = (idx * 5) % 60
    hour = 15 + (idx * 5) // 60
    return {
        "timestamp_utc": f"2012-05-23T{hour:02d}:{minute:02d}:00Z",
        "local_timestamp": f"2012-05-23T{hour-7:02d}:{minute:02d}:00",
        "speed": speed,
        "observed": observed,
    }


def test_anomaly_detection_duration_cooldown_and_separation() -> None:
    # Wednesday hour 8 baseline: median=60.0, mad=2.0
    baselines = {("773869", 2, 8): (60.0, 2.0)}

    # 3 consecutive sharp drops -> 1 traffic_speed_drop anomaly (not 3), then cooldown suppresses next
    rows = [_obs(0, 60.0), _obs(1, 30.0), _obs(2, 28.0), _obs(3, 29.0), _obs(4, 60.0)]
    # Add 1 isolated drop -> ignored due to min_duration_steps=2
    rows.append(_obs(5, 25.0))
    rows.append(_obs(6, 60.0))
    # Add flatline of 6 identical readings -> separate sensor_quality anomaly
    rows.extend([_obs(7 + k, 62.0) for k in range(6)])
    # Add implausible reading -> separate sensor_quality anomaly
    rows.append(_obs(13, 150.0))

    found = detect_anomalies_in_series(
        mode="replay",
        source="test",
        sensor_id="773869",
        rows=rows,
        baselines=baselines,
        mad_z_threshold=3.5,
        min_duration_steps=2,
        cooldown_steps=6,
        flatline_steps=6,
        min_plausible=0.0,
        max_plausible=120.0,
    )
    traffic = [a for a in found if a["anomaly_type"] == "traffic_speed_drop"]
    quality = [a for a in found if a["anomaly_type"] == "sensor_quality"]
    assert len(traffic) == 1
    assert "unusual speed drop" in traffic[0]["message"].lower()
    assert "accident" not in traffic[0]["message"].lower()
    assert len(quality) == 2  # 1 flatline + 1 implausible_range


def test_traffic_patterns_reproducible_from_train_split() -> None:
    if not Path("data/processed/metr-la/targets_raw_train.npy").exists():
        pytest.skip("Real METR-LA processed data not present.")
    pat = compute_traffic_patterns(source_timezone="America/Los_Angeles", unit="speed units (unverified)")
    assert pat["split"] == "train"
    assert pat["year"] == 2012
    assert pat["source_timezone"] == "America/Los_Angeles"
    assert len(pat["hourly_profile"]) == 24
    assert len(pat["insights"]) >= 3
    assert str(pat["am_trough"]["hour"]).zfill(2) in pat["insights"][1]
    assert str(pat["pm_trough"]["hour"]).zfill(2) in pat["insights"][1]
    assert pat["recurrently_congested_sensors"][0]["sensor_id"] in pat["insights"][2]
