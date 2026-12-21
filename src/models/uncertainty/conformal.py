"""Causal split conformal prediction intervals on observed validation targets."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_interval_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float,
) -> float:
    """Winkler / interval score (lower is better)."""
    width = upper - lower
    below = np.maximum(lower - y_true, 0.0)
    above = np.maximum(y_true - upper, 0.0)
    score = width + (2.0 / alpha) * (below + above)
    return float(np.mean(score))


def fit_and_evaluate_split_conformal(
    y_cal: np.ndarray,
    pred_cal: np.ndarray,
    mask_cal: np.ndarray,
    y_eval: np.ndarray,
    pred_eval: np.ndarray,
    mask_eval: np.ndarray,
    nominal_levels: tuple[float, ...] | list[float] = (0.80, 0.90),
) -> dict[str, Any]:
    """Calibrate symmetric split conformal radius on EARLIER observed residuals only."""
    cal_valid = np.asarray(mask_cal, dtype=bool) & np.isfinite(y_cal) & np.isfinite(pred_cal)
    eval_valid = np.asarray(mask_eval, dtype=bool) & np.isfinite(y_eval) & np.isfinite(pred_eval)

    cal_scores = np.abs(np.asarray(y_cal)[cal_valid] - np.asarray(pred_cal)[cal_valid])
    n_cal = int(cal_scores.size)
    if n_cal == 0:
        raise ValueError("No valid observed calibration samples.")

    yt = np.asarray(y_eval)[eval_valid]
    yp = np.asarray(pred_eval)[eval_valid]
    n_eval = int(yt.size)
    if n_eval == 0:
        raise ValueError("No valid observed evaluation samples.")

    levels: dict[str, Any] = {}
    for level in nominal_levels:
        alpha = 1.0 - float(level)
        # Finite-sample conformal quantile: ceil((n + 1) * (1 - alpha)) / n
        q_level = min(1.0, float(np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal))
        radius = float(np.quantile(cal_scores, q_level))
        lower = yp - radius
        upper = yp + radius
        covered = (yt >= lower) & (yt <= upper)
        emp_cov = float(np.mean(covered))
        mean_width = float(2.0 * radius)
        int_score = compute_interval_score(yt, lower, upper, alpha)

        levels[f"{int(round(level * 100))}%"] = {
            "nominal_coverage": float(level),
            "empirical_coverage": round(emp_cov, 4),
            "coverage_error": round(emp_cov - float(level), 4),
            "conformal_radius": round(radius, 4),
            "mean_interval_width": round(mean_width, 4),
            "interval_score": round(int_score, 4),
            "n_calibration": n_cal,
            "n_evaluation": n_eval,
        }

    return levels
