"""Tests for missing-value handling, masking, audit, and imputation causality."""

import numpy as np
import pandas as pd

from src.preprocessing.missing_values import (
    build_missing_audit,
    convert_missing_codes_to_nan,
    impute_causal,
)
from src.preprocessing.outliers import detect_outliers, fit_outlier_thresholds


def test_zero_to_nan_conversion_and_observed_mask():
    idx = pd.date_range("2020-01-01", periods=5, freq="5min")
    df = pd.DataFrame(
        {"s1": [60.0, 0.0, 58.0, np.nan, 62.0], "s2": [50.0, 52.0, 0.0, 0.0, 54.0]},
        index=idx,
    )
    cleaned, obs_mask = convert_missing_codes_to_nan(df, missing_codes=[0.0])

    assert obs_mask.shape == df.shape
    assert obs_mask.dtype == bool
    assert obs_mask[:, 0].tolist() == [True, False, True, False, True]
    assert obs_mask[:, 1].tolist() == [True, True, False, False, True]
    assert np.isnan(cleaned.iloc[1, 0])
    assert np.isnan(cleaned.iloc[3, 0])
    assert np.isnan(cleaned.iloc[2, 1])


def test_causal_ffill_respects_max_gap_and_audit():
    idx = pd.date_range("2020-01-01", periods=7, freq="5min")
    df = pd.DataFrame({"s1": [50.0, 0.0, 0.0, 0.0, 0.0, 60.0, 0.0]}, index=idx)
    cleaned, obs_mask = convert_missing_codes_to_nan(df, missing_codes=[0.0])
    imputed, imp_mask = impute_causal(cleaned, max_ffill_gap=2)

    # First two missing slots filled with 50.0; next two remain NaN.
    assert imputed.iloc[1, 0] == 50.0
    assert imputed.iloc[2, 0] == 50.0
    assert np.isnan(imputed.iloc[3, 0])
    assert np.isnan(imputed.iloc[4, 0])
    # Last missing slot filled with 60.0.
    assert imputed.iloc[6, 0] == 60.0
    assert imp_mask[:, 0].tolist() == [False, True, True, False, False, False, True]

    audit = build_missing_audit(["s1"], obs_mask, imp_mask, excessive_threshold=0.5)
    assert audit["missing_before_count"] == 5
    assert audit["imputed_count"] == 3
    assert audit["remaining_nan_count"] == 2
    assert audit["flagged_sensor_count"] == 1


def test_imputation_causality():
    """Modifying future values after t MUST NOT change imputed values at or before t."""
    idx = pd.date_range("2020-01-01", periods=10, freq="5min")
    base = pd.DataFrame({"s1": [55.0, 0.0, 0.0, 60.0, 0.0, 50.0, 0.0, 65.0, 70.0, 72.0]}, index=idx)
    perturbed = base.copy()
    t = 4
    perturbed.iloc[t + 1 :, 0] = [10.0, 20.0, 30.0, 40.0, 50.0]

    clean_a, _ = convert_missing_codes_to_nan(base, [0.0])
    clean_b, _ = convert_missing_codes_to_nan(perturbed, [0.0])
    imp_a, _ = impute_causal(clean_a, max_ffill_gap=3)
    imp_b, _ = impute_causal(clean_b, max_ffill_gap=3)

    pd.testing.assert_frame_equal(imp_a.iloc[: t + 1], imp_b.iloc[: t + 1])


def test_outlier_flagging_does_not_modify_values():
    idx = pd.date_range("2020-01-01", periods=20, freq="5min")
    vals = np.full(20, 60.0)
    vals[15] = 150.0  # domain invalid
    vals[16] = 5.0    # congestion / statistical tail
    df = pd.DataFrame({"s1": vals}, index=idx)
    thresholds = fit_outlier_thresholds(df.iloc[:12], iqr_multiplier=1.5, min_plausible_speed=0.0, max_plausible_speed=120.0)
    flag_mask, summary = detect_outliers(df, thresholds, rolling_window_steps=6, rolling_z_threshold=3.0, rolling_min_periods=3)

    assert flag_mask[15, 0] is np.True_
    assert summary["domain_invalid_count"] == 1
    assert summary["values_modified"] is False
    assert df.iloc[15, 0] == 150.0
