"""Tests for deterministic selection rule and paired block bootstrap."""

import numpy as np

from src.models.optimization.selection_rule import (
    apply_selection_rule,
    paired_block_bootstrap_mae_diff,
)


def test_selection_rule_tie_break_picks_smaller_model():
    rule = {
        "max_full_network_latency_ms": 5000.0,
        "max_model_size_mb": 50.0,
        "max_robustness_degradation_pct": 100.0,
        "tie_mae_tolerance": 0.05,
    }
    cands = [
        {"name": "big", "mean_mae": 3.00, "model_size_mb": 10.0, "full_network_latency_ms": 100.0},
        {"name": "small", "mean_mae": 3.03, "model_size_mb": 2.0, "full_network_latency_ms": 80.0},
        {"name": "too_big", "mean_mae": 2.50, "model_size_mb": 99.0, "full_network_latency_ms": 10.0},
    ]
    res = apply_selection_rule(cands, rule)
    assert res["winner"] == "small"
    assert res["rejected_candidates"][0]["name"] == "too_big"


def test_paired_block_bootstrap_detects_clear_winner():
    rng = np.random.default_rng(0)
    y = rng.uniform(40, 70, size=200)
    pred_a = y + 0.5
    pred_b = y + 4.0
    blocks = np.repeat(np.arange(10), 20)
    bs = paired_block_bootstrap_mae_diff(y, pred_a, pred_b, blocks, n_resamples=200, random_seed=42)
    assert bs["mean_mae_diff_a_minus_b"] < 0.0
    assert bs["significant"] is True
