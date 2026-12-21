"""Tests for input-only deterministic robustness corruptions."""

import numpy as np

from src.models.evaluation.robustness import (
    array_sha256,
    corrupt_gaussian_noise,
    corrupt_missing_causal,
    summarize_degradation,
)


def test_robustness_input_only_and_deterministic():
    rng = np.random.default_rng(0)
    speed = rng.uniform(40.0, 70.0, size=(30, 4)).astype(np.float32)
    obs = np.ones((30, 4), dtype=bool)
    sha_before = array_sha256(speed)

    c1, m1 = corrupt_missing_causal(speed, obs, missing_fraction=0.2, max_ffill_gap=2, seed=42)
    c2, m2 = corrupt_missing_causal(speed, obs, missing_fraction=0.2, max_ffill_gap=2, seed=42)
    assert np.array_equal(m1, m2)
    assert np.allclose(c1, c2, equal_nan=True)
    assert array_sha256(speed) == sha_before

    n1 = corrupt_gaussian_noise(speed, obs, np.array([5.0, 5.0, 5.0, 5.0]), 0.1, seed=7)
    n2 = corrupt_gaussian_noise(speed, obs, np.array([5.0, 5.0, 5.0, 5.0]), 0.1, seed=7)
    assert np.allclose(n1, n2)
    assert array_sha256(speed) == sha_before

    s = summarize_degradation(3.0, [3.3, 3.6])
    assert s["mae_degradation_pct"] == 15.0
