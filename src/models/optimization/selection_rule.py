"""Mechanical model selection rule and paired daily-block bootstrap CIs."""

from __future__ import annotations

from typing import Any

import numpy as np


def paired_block_bootstrap_mae_diff(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    block_ids: np.ndarray,
    n_resamples: int = 500,
    confidence_level: float = 0.95,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Paired block bootstrap for mean(|pred_a - y| - |pred_b - y|) over timestamp blocks.

    Negative diff means model A has lower MAE than model B.
    """
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    pa = np.asarray(pred_a, dtype=np.float64).ravel()
    pb = np.asarray(pred_b, dtype=np.float64).ravel()
    blks = np.asarray(block_ids).ravel()

    valid = np.isfinite(yt) & np.isfinite(pa) & np.isfinite(pb)
    yt, pa, pb, blks = yt[valid], pa[valid], pb[valid], blks[valid]
    diffs = np.abs(pa - yt) - np.abs(pb - yt)

    uniq_blocks, inv = np.unique(blks, return_inverse=True)
    block_sums = np.bincount(inv, weights=diffs)
    block_counts = np.bincount(inv).astype(np.float64)
    n_blocks = len(uniq_blocks)

    point_diff = float(np.sum(block_sums) / np.maximum(np.sum(block_counts), 1.0))
    rng = np.random.default_rng(int(random_seed))
    boot_vals = np.empty(int(n_resamples), dtype=np.float64)
    for i in range(int(n_resamples)):
        pick = rng.integers(0, n_blocks, size=n_blocks)
        boot_vals[i] = float(np.sum(block_sums[pick]) / np.maximum(np.sum(block_counts[pick]), 1.0))

    alpha = 1.0 - float(confidence_level)
    ci_low = float(np.percentile(boot_vals, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boot_vals, 100.0 * (1.0 - alpha / 2.0)))
    crosses_zero = bool(ci_low <= 0.0 <= ci_high)

    return {
        "n_blocks": int(n_blocks),
        "n_resamples": int(n_resamples),
        "confidence_level": float(confidence_level),
        "mean_mae_diff_a_minus_b": round(point_diff, 4),
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
        "crosses_zero": crosses_zero,
        "significant": not crosses_zero,
    }


def apply_selection_rule(
    candidates: list[dict[str, Any]],
    rule: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically select the winning candidate using the pre-written rule.

    Each candidate dict must include:
        name, mean_mae, model_size_mb, full_network_latency_ms,
        robustness_degradation_pct (optional, defaults 0.0).
    """
    max_lat = float(rule["max_full_network_latency_ms"])
    max_size = float(rule["max_model_size_mb"])
    max_rob = float(rule["max_robustness_degradation_pct"])
    tie_tol = float(rule.get("tie_mae_tolerance", 0.02))

    eligible: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for c in candidates:
        reasons: list[str] = []
        if float(c["full_network_latency_ms"]) > max_lat:
            reasons.append(f"latency {c['full_network_latency_ms']:.2f}ms > {max_lat}ms")
        if float(c["model_size_mb"]) > max_size:
            reasons.append(f"size {c['model_size_mb']:.2f}MB > {max_size}MB")
        rob = float(c.get("robustness_degradation_pct", 0.0))
        if rob > max_rob:
            reasons.append(f"robustness degradation {rob:.1f}% > {max_rob}%")
        if reasons:
            rejected.append({"name": c["name"], "reasons": reasons})
        else:
            eligible.append(c)

    if not eligible:
        raise ValueError(f"No candidate satisfied all selection constraints: {rejected}")

    sorted_by_mae = sorted(eligible, key=lambda x: float(x["mean_mae"]))
    best_mae = float(sorted_by_mae[0]["mean_mae"])
    tied_group = [c for c in sorted_by_mae if float(c["mean_mae"]) - best_mae <= tie_tol]

    # Tie-break: smaller model size, then faster full-network latency.
    winner = min(
        tied_group,
        key=lambda x: (float(x["model_size_mb"]), float(x["full_network_latency_ms"])),
    )
    return {
        "winner": winner["name"],
        "winner_metrics": winner,
        "best_mae_raw": round(best_mae, 4),
        "tied_candidates": [c["name"] for c in tied_group],
        "eligible_candidates": [c["name"] for c in sorted_by_mae],
        "rejected_candidates": rejected,
        "rule_applied": dict(rule),
    }
