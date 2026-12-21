"""Grouped permutation importance on validation data (never test data)."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_grouped_permutation_importance(
    model: Any,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_groups: dict[str, list[int]],
    n_repeats: int = 3,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Compute increase in MAE when permuting each correlated feature group together."""
    rng = np.random.default_rng(random_seed)
    base_pred = model.predict(X_val)
    base_mae = float(np.mean(np.abs(base_pred - y_val)))

    results: dict[str, Any] = {"baseline_mae": round(base_mae, 4), "groups": {}}
    n_rows = X_val.shape[0]

    for group_name, col_indices in feature_groups.items():
        if not col_indices:
            continue
        deltas: list[float] = []
        for _ in range(n_repeats):
            perm = rng.permutation(n_rows)
            X_perm = X_val.copy()
            X_perm[:, col_indices] = X_val[perm][:, col_indices]
            perm_pred = model.predict(X_perm)
            perm_mae = float(np.mean(np.abs(perm_pred - y_val)))
            deltas.append(perm_mae - base_mae)
        results["groups"][group_name] = {
            "n_features": len(col_indices),
            "mae_increase_mean": round(float(np.mean(deltas)), 4),
            "mae_increase_std": round(float(np.std(deltas)), 4),
        }

    return results
