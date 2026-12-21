"""Seeded input-only robustness corruption suite (never modifies targets or originals)."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd


def array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def corrupt_missing_causal(
    speed_orig: np.ndarray,
    observed_mask: np.ndarray,
    missing_fraction: float,
    max_ffill_gap: int = 6,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Inject missing readings as NaN + observed mask and apply causal ffill only."""
    rng = np.random.default_rng(int(seed))
    new_obs = observed_mask.copy()
    drop_mask = rng.random(size=speed_orig.shape) < float(missing_fraction)
    new_obs &= ~drop_mask

    corrupted = np.where(new_obs, speed_orig, np.nan).astype(np.float64)
    filled = pd.DataFrame(corrupted).ffill(limit=int(max_ffill_gap)).to_numpy(dtype=np.float32)
    return filled, new_obs


def corrupt_gaussian_noise(
    speed_orig: np.ndarray,
    observed_mask: np.ndarray,
    sensor_train_std: np.ndarray,
    sigma_fraction: float,
    seed: int = 42,
) -> np.ndarray:
    """Add per-sensor scaled Gaussian noise to observed input speeds in original units."""
    rng = np.random.default_rng(int(seed))
    scale = (np.asarray(sensor_train_std, dtype=np.float32) * float(sigma_fraction))[None, :]
    noise = rng.normal(loc=0.0, scale=scale, size=speed_orig.shape).astype(np.float32)
    return np.where(observed_mask, speed_orig + noise, np.nan).astype(np.float32)


def corrupt_whole_sensor_outage(
    speed_orig: np.ndarray,
    observed_mask: np.ndarray,
    outage_steps: int = 6,
    n_sensors_out: int = 10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate contiguous outages on a seeded subset of sensors."""
    rng = np.random.default_rng(int(seed))
    new_obs = observed_mask.copy()
    n_time, n_sensors = speed_orig.shape
    k = min(int(n_sensors_out), n_sensors)
    chosen_sensors = rng.choice(n_sensors, size=k, replace=False)
    for s in chosen_sensors:
        start = int(rng.integers(0, max(1, n_time - outage_steps)))
        new_obs[start : start + outage_steps, s] = False
    corrupted = np.where(new_obs, speed_orig, np.nan).astype(np.float64)
    filled = pd.DataFrame(corrupted).ffill(limit=6).to_numpy(dtype=np.float32)
    return filled, new_obs


def summarize_degradation(
    clean_mae: float,
    corrupted_maes: list[float],
) -> dict[str, Any]:
    arr = np.asarray(corrupted_maes, dtype=np.float64)
    mean_mae = float(np.mean(arr))
    std_mae = float(np.std(arr))
    deg_pct = ((mean_mae - float(clean_mae)) / max(float(clean_mae), 1e-8)) * 100.0
    return {
        "clean_mae": round(float(clean_mae), 4),
        "corrupted_mae_mean": round(mean_mae, 4),
        "corrupted_mae_std": round(std_mae, 4),
        "mae_degradation_abs": round(mean_mae - float(clean_mae), 4),
        "mae_degradation_pct": round(float(deg_pct), 2),
        "n_repeats": int(len(corrupted_maes)),
    }
