"""Tests for Phase 2 data validation."""

import numpy as np
import pandas as pd

from src.data.validator import measure_sampling_interval_minutes, validate_traffic_dataframe


def test_validate_clean_dataframe():
    idx = pd.date_range("2020-01-01", periods=10, freq="5min")
    df = pd.DataFrame({"s1": np.full(10, 60.0), "s2": np.full(10, 55.0)}, index=idx)
    report = validate_traffic_dataframe(
        df,
        dataset_name="synthetic",
        validation_cfg={
            "expected_freq_minutes": 5,
            "allow_negative_values": False,
            "max_plausible_speed": 120.0,
        },
    )
    assert report["valid"] is True
    assert report["timestamp_checks"]["duplicate_timestamps"] == 0
    assert report["timestamp_checks"]["measured_interval_minutes"] == 5.0
    assert report["timestamp_checks"]["is_timezone_naive"] is True
    assert report["value_checks"]["negative_count"] == 0


def test_validate_detects_duplicate_timestamps():
    idx = pd.DatetimeIndex(
        [
            "2020-01-01 00:00:00",
            "2020-01-01 00:05:00",
            "2020-01-01 00:05:00",
            "2020-01-01 00:10:00",
        ]
    )
    df = pd.DataFrame({"s1": [60.0, 61.0, 61.0, 62.0]}, index=idx)
    report = validate_traffic_dataframe(
        df,
        dataset_name="dup",
        validation_cfg={"expected_freq_minutes": 5, "allow_negative_values": False, "max_plausible_speed": 120.0},
    )
    assert report["valid"] is False
    assert report["timestamp_checks"]["duplicate_timestamps"] == 1
    assert any("duplicate timestamps" in msg for msg in report["issues"])


def test_validate_detects_invalid_readings():
    idx = pd.date_range("2020-01-01", periods=4, freq="5min")
    df = pd.DataFrame({"s1": [-5.0, 60.0, 200.0, np.inf]}, index=idx)
    report = validate_traffic_dataframe(
        df,
        dataset_name="bad_vals",
        validation_cfg={"expected_freq_minutes": 5, "allow_negative_values": False, "max_plausible_speed": 120.0},
    )
    assert report["valid"] is False
    assert report["value_checks"]["negative_count"] == 1
    assert report["value_checks"]["above_max_plausible_count"] == 2
    assert report["value_checks"]["inf_count"] == 1


def test_measure_sampling_interval_with_gap():
    idx = pd.DatetimeIndex(
        [
            "2020-01-01 00:00:00",
            "2020-01-01 00:05:00",
            "2020-01-01 00:10:00",
            "2020-01-01 00:40:00",
        ]
    )
    assert measure_sampling_interval_minutes(idx) == 5.0
