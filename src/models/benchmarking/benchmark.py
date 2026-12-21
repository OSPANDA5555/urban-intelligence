"""Standardized latency, throughput, memory, and environment benchmark harness."""

from __future__ import annotations

import os
import platform
import sys
import time
from typing import Any, Callable

import numpy as np
import psutil
import sklearn


def capture_environment_metadata(extra_versions: dict[str, str] | None = None) -> dict[str, Any]:
    """Record OS, CPU, RAM, Python, and ML library versions."""
    vm = psutil.virtual_memory()
    env: dict[str, Any] = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "cpu_count_logical": os.cpu_count(),
        "ram_total_gb": round(vm.total / (1024 ** 3), 2),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
    }
    if extra_versions:
        env.update(extra_versions)
    return env


def benchmark_callable(
    fn: Callable[[], Any],
    warmup_runs: int = 3,
    n_repetitions: int = 15,
) -> dict[str, Any]:
    """Time `fn()` with warm-up runs and report median, p95, min, max (ms) and RSS."""
    proc = psutil.Process(os.getpid())
    for _ in range(int(warmup_runs)):
        fn()

    times_ms: list[float] = []
    peak_rss_mb = proc.memory_info().rss / (1024 ** 2)
    for _ in range(int(n_repetitions)):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        rss = proc.memory_info().rss / (1024 ** 2)
        if rss > peak_rss_mb:
            peak_rss_mb = rss

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "warmup_runs": int(warmup_runs),
        "n_repetitions": int(n_repetitions),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "peak_rss_mb": round(float(peak_rss_mb), 2),
    }
