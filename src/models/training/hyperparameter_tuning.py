"""Timestamp-grouped expanding-window splits and validation-only tuning helpers."""

from __future__ import annotations

from typing import Iterator

import numpy as np


def expanding_timestamp_splits(
    n_timestamps: int,
    n_splits: int = 3,
    horizon_gap_steps: int = 12,
    min_train_timestamps: int | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_ts_indices, val_ts_indices) with a gap >= horizon_gap_steps.

    Splits strictly along the TIMESTAMP axis so all sensors at a given timestamp
    stay in the same fold and training targets at `t + h` never overlap validation.
    """
    if n_splits < 1:
        raise ValueError(f"n_splits must be >= 1, got {n_splits}")
    if horizon_gap_steps < 1:
        raise ValueError(f"horizon_gap_steps must be >= 1, got {horizon_gap_steps}")

    usable = n_timestamps - horizon_gap_steps * n_splits
    if usable <= n_splits:
        raise ValueError(
            f"Not enough timestamps ({n_timestamps}) for n_splits={n_splits} "
            f"and horizon_gap_steps={horizon_gap_steps}."
        )

    fold_val_size = max(1, (n_timestamps - (min_train_timestamps or n_timestamps // 2) - horizon_gap_steps * n_splits) // n_splits)
    first_train_end = n_timestamps - n_splits * (fold_val_size + horizon_gap_steps)
    if min_train_timestamps is not None:
        first_train_end = max(first_train_end, min_train_timestamps)

    for k in range(n_splits):
        train_end = first_train_end + k * (fold_val_size + horizon_gap_steps)
        val_start = train_end + horizon_gap_steps
        val_end = min(n_timestamps, val_start + fold_val_size)
        if train_end <= 0 or val_start >= val_end:
            continue
        yield np.arange(0, train_end, dtype=np.int64), np.arange(val_start, val_end, dtype=np.int64)
