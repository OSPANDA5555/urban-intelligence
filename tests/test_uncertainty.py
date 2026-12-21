"""Tests for split conformal prediction interval calibration and coverage."""

import numpy as np

from src.models.uncertainty.conformal import fit_and_evaluate_split_conformal


def test_conformal_coverage_close_to_nominal_and_masked():
    rng = np.random.default_rng(42)
    n = 2000
    y_cal = rng.normal(60.0, 5.0, size=n)
    pred_cal = np.full(n, 60.0)
    mask_cal = np.ones(n, dtype=bool)
    mask_cal[:50] = False
    y_cal[:50] = np.nan

    y_eval = rng.normal(60.0, 5.0, size=n)
    pred_eval = np.full(n, 60.0)
    mask_eval = np.ones(n, dtype=bool)
    mask_eval[:20] = False
    y_eval[:20] = np.nan

    res = fit_and_evaluate_split_conformal(y_cal, pred_cal, mask_cal, y_eval, pred_eval, mask_eval, [0.80, 0.90])
    assert abs(res["80%"]["empirical_coverage"] - 0.80) < 0.05
    assert abs(res["90%"]["empirical_coverage"] - 0.90) < 0.05
    assert res["80%"]["n_calibration"] == n - 50
    assert res["80%"]["n_evaluation"] == n - 20
