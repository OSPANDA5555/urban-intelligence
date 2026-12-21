"""Tests for advanced slice-based error analysis."""

import numpy as np
import pandas as pd

from src.models.evaluation.advanced_error_analysis import (
    assign_congestion_bins,
    run_advanced_error_analysis,
)


def test_congestion_bins_and_slice_metrics():
    ff = np.array([60.0, 60.0, 60.0, 60.0])
    speeds = np.array([15.0, 30.0, 45.0, 58.0])
    bins = assign_congestion_bins(
        speeds, ff, {"severe_max_ratio": 0.4, "high_max_ratio": 0.65, "moderate_max_ratio": 0.85}
    )
    assert bins.tolist() == ["severe", "high", "moderate", "low"]

    ts = pd.date_range("2020-01-06 08:00:00", periods=4, freq="5min").strftime("%Y-%m-%dT%H:%M:%S").to_numpy()
    res = run_advanced_error_analysis(
        y_true=speeds,
        y_pred=speeds + 1.0,
        last_observed_speed=speeds,
        sensor_indices=np.zeros(4, dtype=np.int32),
        timestamps_str=ts,
        free_flow_speeds=np.array([60.0], dtype=np.float32),
        time_buckets={"morning_peak": [7, 10]},
        congestion_thresholds={"severe_max_ratio": 0.4, "high_max_ratio": 0.65, "moderate_max_ratio": 0.85},
        min_samples_per_slice=2,
    )
    assert res["by_time_of_day"]["morning_peak"]["mae"] == 1.0
    assert res["by_congestion_last_input"]["severe"]["status"] == "insufficient_samples"
