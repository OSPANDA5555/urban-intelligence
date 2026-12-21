"""Tests for performance benchmark harness and environment capture."""

import numpy as np

from src.models.benchmarking.benchmark import benchmark_callable, capture_environment_metadata


def test_benchmark_harness_and_environment():
    arr = np.ones((100, 100), dtype=np.float32)
    res = benchmark_callable(lambda: arr @ arr, warmup_runs=2, n_repetitions=5)
    assert res["median_ms"] >= 0.0
    assert res["p95_ms"] >= res["median_ms"]
    assert res["peak_rss_mb"] > 0.0

    env = capture_environment_metadata({"custom": "1.0"})
    assert "os" in env and "python" in env and env["custom"] == "1.0"
