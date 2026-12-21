"""Leakage prevention tests: tuning split gaps, chronology, and tabular causality."""

import numpy as np
import pandas as pd

from src.features.historical_features import build_tabular_historical_features
from src.features.temporal_features import extract_temporal_features
from src.models.training.hyperparameter_tuning import expanding_timestamp_splits
from src.preprocessing.cleaning import compute_chronological_splits


def test_expanding_timestamp_splits_have_gap_and_no_overlap():
    horizon_gap = 12
    folds = list(expanding_timestamp_splits(n_timestamps=200, n_splits=3, horizon_gap_steps=horizon_gap, min_train_timestamps=80))
    assert len(folds) == 3
    for tr_idx, val_idx in folds:
        assert tr_idx.max() < val_idx.min()
        gap = int(val_idx.min() - tr_idx.max() - 1)
        assert gap >= horizon_gap - 1
        assert len(np.intersect1d(tr_idx, val_idx)) == 0


def test_chronology_strict_ordering():
    ts = pd.date_range("2020-01-01", periods=100, freq="5min")
    splits = compute_chronological_splits(100, 0.70, 0.15, 0.15)
    tr_end = ts[splits["train"][1] - 1]
    va_start = ts[splits["val"][0]]
    va_end = ts[splits["val"][1] - 1]
    te_start = ts[splits["test"][0]]
    assert tr_end < va_start
    assert va_end < te_start


def test_tabular_future_perturbation_still_no_leakage():
    idx = pd.date_range("2020-01-01", periods=40, freq="5min")
    rng = np.random.default_rng(99)
    df_a = pd.DataFrame({"s0": rng.uniform(20, 70, size=40)}, index=idx)
    df_b = df_a.copy()
    t = 20
    df_b.iloc[t + 1 :, 0] = -999.0

    tf = extract_temporal_features(idx)
    fa = build_tabular_historical_features(df_a, tf, lag_steps=[1, 2, 3], rolling_window_minutes=[15, 60], sampling_interval_minutes=5.0, sensor_id="s0")
    fb = build_tabular_historical_features(df_b, tf, lag_steps=[1, 2, 3], rolling_window_minutes=[15, 60], sampling_interval_minutes=5.0, sensor_id="s0")
    pd.testing.assert_frame_equal(fa.iloc[: t + 1], fb.iloc[: t + 1])
