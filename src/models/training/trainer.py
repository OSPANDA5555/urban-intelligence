"""Phase 3 tabular dataset builder using Phase 2 processed artifacts.

Never re-implements Phase 2 preprocessing, never loads raw adjacency/pickle
files, and enforces strict causality (features at time t use <= t only).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features.temporal_features import extract_temporal_features
from src.preprocessing.normalization import TrafficScaler
from src.utils.config import get_project_paths, load_config
from src.utils.preprocessing_config import minutes_to_steps


@dataclass(frozen=True)
class TabularSplitData:
    """Flat float32 tabular representation of a single chronological split."""

    X: np.ndarray
    y_original: np.ndarray
    y_observed_mask: np.ndarray
    sensor_indices: np.ndarray
    time_of_week_slots: np.ndarray
    timestamps: np.ndarray
    n_total_candidate_rows: int
    n_excluded_missing_targets: int


def compute_dataset_fingerprint(processed_dir: Path) -> str:
    """Compute a deterministic SHA-256 fingerprint of Phase 2 manifest and artifacts."""
    manifest_path = processed_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload = {
        "dataset": manifest["dataset"],
        "splits": manifest["splits"],
        "artifact_sha256_local": manifest.get("artifact_sha256_local", {}),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_phase2_artifacts(
    dataset_name: str,
    config: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load Phase 2 manifest, scaler, sensor IDs, timestamps, and split arrays."""
    cfg = config if config is not None else load_config()
    paths = get_project_paths(cfg, base_dir=base_dir)
    processed_dir = paths["processed_dir"] / dataset_name

    manifest_path = processed_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Phase 2 manifest not found at {manifest_path}. Run Phase 2 first."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scaler = TrafficScaler.load_json(processed_dir / "scaler.json")
    sensor_ids = json.loads((processed_dir / "sensor_ids.json").read_text(encoding="utf-8"))
    timestamps = np.load(processed_dir / "timestamps.npy", allow_pickle=False)

    splits: dict[str, dict[str, np.ndarray]] = {}
    for split_name in ("train", "val", "test"):
        splits[split_name] = {
            "features": np.load(processed_dir / f"features_{split_name}.npy"),
            "targets_raw": np.load(processed_dir / f"targets_raw_{split_name}.npy"),
            "observed_mask": np.load(processed_dir / f"observed_mask_{split_name}.npy"),
        }

    return {
        "processed_dir": processed_dir,
        "manifest": manifest,
        "scaler": scaler,
        "sensor_ids": sensor_ids,
        "timestamps": timestamps,
        "splits": splits,
        "fingerprint": compute_dataset_fingerprint(processed_dir),
    }


def compute_train_sensor_stats(
    targets_raw_train: np.ndarray,
    observed_mask_train: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-sensor mean and std strictly from OBSERVED training values."""
    masked = np.where(observed_mask_train, targets_raw_train, np.nan).astype(np.float64)
    with np.errstate(all="ignore"):
        means = np.nanmean(masked, axis=0)
        stds = np.nanstd(masked, axis=0)
    global_mean = float(np.nanmean(masked)) if np.isfinite(np.nanmean(masked)) else 0.0
    global_std = float(np.nanstd(masked)) if np.isfinite(np.nanstd(masked)) else 1.0
    means = np.where(np.isfinite(means), means, global_mean).astype(np.float32)
    stds = np.where(np.isfinite(stds) & (stds > 1e-6), stds, global_std).astype(np.float32)
    return means, stds


def get_feature_names_and_groups(
    lag_steps: list[int] | tuple[int, ...],
    rolling_window_minutes: list[int] | tuple[int, ...],
    include_sensor_stats: bool = True,
    include_latest_observed_flag: bool = True,
) -> tuple[list[str], dict[str, list[int]]]:
    """Return ordered feature names and logical feature groups for permutation importance."""
    names: list[str] = ["speed_t"]
    groups: dict[str, list[int]] = {"lags": [0], "rolling": [], "temporal": [], "sensor_stats": []}

    for lag in lag_steps:
        groups["lags"].append(len(names))
        names.append(f"lag_{int(lag)}")

    for win_min in rolling_window_minutes:
        label = f"{int(win_min)}m"
        for stat in ("mean", "std", "min", "max"):
            groups["rolling"].append(len(names))
            names.append(f"roll_{stat}_{label}")

    for tcol in (
        "sin_time_of_day",
        "cos_time_of_day",
        "sin_dow",
        "cos_dow",
        "is_weekend",
        "is_peak_hour",
    ):
        groups["temporal"].append(len(names))
        names.append(tcol)

    if include_latest_observed_flag:
        groups["lags"].append(len(names))
        names.append("latest_observed")

    if include_sensor_stats:
        groups["sensor_stats"].append(len(names))
        names.append("sensor_train_mean")
        groups["sensor_stats"].append(len(names))
        names.append("sensor_train_std")

    return names, {k: v for k, v in groups.items() if v}


def _compute_trailing_rolling_matrix(
    values_2d: np.ndarray,
    window_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal trailing rolling stats (mean, std, min, max) along axis=0."""
    df = pd.DataFrame(values_2d)
    r = df.rolling(window=window_steps, min_periods=1, center=False)
    mean = r.mean().to_numpy(dtype=np.float32)
    std = r.std(ddof=0).fillna(0.0).to_numpy(dtype=np.float32)
    vmin = r.min().to_numpy(dtype=np.float32)
    vmax = r.max().to_numpy(dtype=np.float32)
    return mean, std, vmin, vmax


def select_strided_timestamps(
    n_valid_anchors: int,
    max_timestamps: int | None,
    start_offset: int = 0,
) -> np.ndarray:
    """Deterministically select up to `max_timestamps` evenly spaced anchor indices."""
    all_idx = np.arange(start_offset, start_offset + n_valid_anchors, dtype=np.int64)
    if max_timestamps is None or len(all_idx) <= max_timestamps:
        return all_idx
    pick = np.linspace(0, len(all_idx) - 1, num=max_timestamps, dtype=np.int64)
    return all_idx[pick]


def build_tabular_split(
    split_features: np.ndarray,
    split_targets_raw: np.ndarray,
    split_observed_mask: np.ndarray,
    split_timestamps_str: np.ndarray,
    scaler: TrafficScaler,
    horizon_steps: int,
    lag_steps: list[int] | tuple[int, ...],
    rolling_window_minutes: list[int] | tuple[int, ...],
    sampling_interval_minutes: float,
    sensor_train_mean: np.ndarray,
    sensor_train_std: np.ndarray,
    am_peak_hours: tuple[int, int] | list[int] = (7, 10),
    pm_peak_hours: tuple[int, int] | list[int] = (16, 19),
    include_sensor_stats: bool = True,
    include_latest_observed_flag: bool = True,
    max_timestamps: int | None = None,
    chunk_size_timestamps: int = 2000,
) -> TabularSplitData:
    """Build observed-target float32 tabular matrix for one split and horizon."""
    n_time, n_sensors, _ = split_features.shape
    max_lag = max(lag_steps) if lag_steps else 0
    max_roll_steps = max(
        (minutes_to_steps(float(w), sampling_interval_minutes) for w in rolling_window_minutes),
        default=1,
    )
    first_anchor = max(max_lag, max_roll_steps - 1)
    last_anchor_excl = n_time - int(horizon_steps)
    if last_anchor_excl <= first_anchor:
        raise ValueError(
            f"Split length {n_time} too short for first_anchor={first_anchor}, horizon={horizon_steps}."
        )

    anchor_indices = select_strided_timestamps(
        n_valid_anchors=last_anchor_excl - first_anchor,
        max_timestamps=max_timestamps,
        start_offset=first_anchor,
    )

    # Inverse-transform speed channel back to ORIGINAL units so baselines & metrics share units.
    speed_orig = scaler.inverse_transform(split_features[:, :, 0]).astype(np.float32)

    dt_index = pd.to_datetime(split_timestamps_str)
    temporal_df = extract_temporal_features(
        dt_index,
        am_peak_hours=am_peak_hours,
        pm_peak_hours=pm_peak_hours,
        sampling_interval_minutes=sampling_interval_minutes,
    )
    tow_slots = (
        temporal_df["day_of_week"].to_numpy(dtype=np.int32) * 288
        + temporal_df["time_interval"].to_numpy(dtype=np.int32)
    )

    # Precompute rolling stats once per split (strictly trailing, zero leakage).
    roll_arrays: list[np.ndarray] = []
    for win_min in rolling_window_minutes:
        steps = minutes_to_steps(float(win_min), sampling_interval_minutes)
        rm, rs, rmin, rmax = _compute_trailing_rolling_matrix(speed_orig, steps)
        roll_arrays.extend([rm, rs, rmin, rmax])

    temporal_cols = [
        temporal_df[c].to_numpy(dtype=np.float32)
        for c in (
            "sin_time_of_day",
            "cos_time_of_day",
            "sin_dow",
            "cos_dow",
            "is_weekend",
            "is_peak_hour",
        )
    ]

    sensor_id_grid = np.arange(n_sensors, dtype=np.int32)

    X_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    m_chunks: list[np.ndarray] = []
    s_chunks: list[np.ndarray] = []
    tow_chunks: list[np.ndarray] = []
    ts_chunks: list[np.ndarray] = []
    total_candidates = 0
    excluded_missing = 0

    for c_start in range(0, len(anchor_indices), chunk_size_timestamps):
        t_idx = anchor_indices[c_start : c_start + chunk_size_timestamps]
        tgt_idx = t_idx + int(horizon_steps)

        y_block = split_targets_raw[tgt_idx]  # (chunk_t, sensors)
        m_block = split_observed_mask[tgt_idx]  # (chunk_t, sensors)
        valid_block = m_block & np.isfinite(y_block)

        total_candidates += int(y_block.size)
        excluded_missing += int((~valid_block).sum())
        if not np.any(valid_block):
            continue

        row_pos, col_pos = np.nonzero(valid_block)
        abs_t = t_idx[row_pos]

        feat_cols: list[np.ndarray] = [speed_orig[abs_t, col_pos]]
        for lag in lag_steps:
            feat_cols.append(speed_orig[abs_t - int(lag), col_pos])
        for arr in roll_arrays:
            feat_cols.append(arr[abs_t, col_pos])
        for t_arr in temporal_cols:
            feat_cols.append(t_arr[abs_t])
        if include_latest_observed_flag:
            feat_cols.append(split_observed_mask[abs_t, col_pos].astype(np.float32))
        if include_sensor_stats:
            feat_cols.append(sensor_train_mean[col_pos])
            feat_cols.append(sensor_train_std[col_pos])

        X_chunks.append(np.column_stack(feat_cols).astype(np.float32, copy=False))
        y_chunks.append(y_block[row_pos, col_pos].astype(np.float32, copy=False))
        m_chunks.append(m_block[row_pos, col_pos])
        s_chunks.append(sensor_id_grid[col_pos])
        tow_chunks.append(tow_slots[abs_t])
        ts_chunks.append(split_timestamps_str[abs_t])

    return TabularSplitData(
        X=np.concatenate(X_chunks, axis=0),
        y_original=np.concatenate(y_chunks, axis=0),
        y_observed_mask=np.concatenate(m_chunks, axis=0),
        sensor_indices=np.concatenate(s_chunks, axis=0),
        time_of_week_slots=np.concatenate(tow_chunks, axis=0),
        timestamps=np.concatenate(ts_chunks, axis=0),
        n_total_candidate_rows=total_candidates,
        n_excluded_missing_targets=excluded_missing,
    )
