"""End-to-end deterministic Phase 2 preprocessing pipeline."""

from __future__ import annotations

import hashlib
import json
import logging
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.loader import load_traffic_hdf5
from src.data.validator import (
    measure_sampling_interval_minutes,
    save_validation_report,
    validate_traffic_dataframe,
)
from src.features.sequence_generator import HorizonSpec, TrafficWindowDataset
from src.features.temporal_features import (
    SEQUENCE_FEATURE_NAMES,
    build_sequence_feature_tensor,
    extract_temporal_features,
)
from src.preprocessing.missing_values import (
    build_missing_audit,
    convert_missing_codes_to_nan,
    impute_causal,
)
from src.preprocessing.normalization import TrafficScaler
from src.preprocessing.outliers import detect_outliers, fit_outlier_thresholds
from src.utils.config import get_project_paths, load_config
from src.utils.preprocessing_config import load_preprocessing_config

logger = logging.getLogger(__name__)


def compute_chronological_splits(
    n_rows: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> dict[str, tuple[int, int]]:
    """Compute non-overlapping chronological index ranges [start, end)."""
    total = float(train_ratio) + float(val_ratio) + float(test_ratio)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}")
    if n_rows < 3:
        raise ValueError(f"Need at least 3 rows to split, got {n_rows}")

    n_train = int(round(n_rows * train_ratio))
    n_test = int(round(n_rows * test_ratio))
    n_val = n_rows - n_train - n_test

    if min(n_train, n_val, n_test) <= 0:
        raise ValueError(
            f"Split produced an empty partition for n_rows={n_rows}: "
            f"train={n_train}, val={n_val}, test={n_test}"
        )

    return {
        "train": (0, n_train),
        "val": (n_train, n_train + n_val),
        "test": (n_train + n_val, n_rows),
    }


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def run_preprocessing_pipeline(
    dataset_name: str | None = None,
    config: dict[str, Any] | None = None,
    preprocessing_cfg: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
    raw_df_override: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Run the full deterministic Phase 2 preprocessing pipeline.

    All paths are resolved from configs/config.yaml; all parameters come from
    configs/preprocessing.yaml. Never modifies raw data or unpickles any file.
    """
    tracemalloc.start()
    t0 = time.perf_counter()

    cfg = config if config is not None else load_config()
    p_cfg = (
        preprocessing_cfg
        if preprocessing_cfg is not None
        else load_preprocessing_config()
    )
    ds_name = (dataset_name or p_cfg["dataset"]["primary_dataset"]).lower()
    np.random.seed(int(p_cfg["dataset"].get("random_seed", 42)))

    paths = get_project_paths(cfg, base_dir=base_dir)
    out_dir = paths["processed_dir"] / ds_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load raw wide DataFrame (timestamps x sensors).
    raw_df = (
        raw_df_override.copy()
        if raw_df_override is not None
        else load_traffic_hdf5(ds_name, config=cfg, base_dir=base_dir)
    )
    sensor_ids = [str(c) for c in raw_df.columns]
    timestamps = raw_df.index

    # 2. Validate raw data structure, timestamps, sensor IDs, and values.
    validation_report = validate_traffic_dataframe(
        raw_df,
        dataset_name=ds_name,
        validation_cfg=p_cfg["validation"],
    )
    validation_path = save_validation_report(
        validation_report,
        out_dir / "validation_report.json",
    )

    measured_interval_min = measure_sampling_interval_minutes(timestamps)

    # 3. Compute chronological split boundaries BEFORE fitting any statistics.
    split_cfg = p_cfg["split"]
    split_ranges = compute_chronological_splits(
        n_rows=len(raw_df),
        train_ratio=float(split_cfg["train_ratio"]),
        val_ratio=float(split_cfg["val_ratio"]),
        test_ratio=float(split_cfg["test_ratio"]),
    )
    train_start, train_end = split_ranges["train"]

    # 4. Missing-value conversion, masking, causal imputation, and audit.
    mv_cfg = p_cfg["missing_values"]
    df_with_nan, observed_mask = convert_missing_codes_to_nan(
        raw_df,
        missing_codes=mv_cfg["missing_value_codes"],
    )
    # Keep RAW targets (never imputed!) as float32 with NaN where missing.
    targets_raw = df_with_nan.to_numpy(dtype=np.float32, copy=True)

    df_imputed, imputed_mask = impute_causal(
        df_with_nan,
        max_ffill_gap=int(mv_cfg["max_ffill_gap"]),
        allow_train_only_interpolation=bool(mv_cfg["allow_train_only_interpolation"]),
        train_end_idx=train_end,
    )
    missing_audit = build_missing_audit(
        sensor_ids=sensor_ids,
        observed_mask=observed_mask,
        imputed_mask=imputed_mask,
        excessive_threshold=float(mv_cfg["excessive_missing_threshold"]),
    )

    # 5. Outlier flagging (thresholds fitted on observed TRAIN values only; flag only).
    out_cfg = p_cfg["outliers"]
    outlier_thresholds = fit_outlier_thresholds(
        df_with_nan.iloc[train_start:train_end],
        iqr_multiplier=float(out_cfg["iqr_multiplier"]),
        min_plausible_speed=float(p_cfg["validation"]["min_plausible_speed"]),
        max_plausible_speed=float(p_cfg["validation"]["max_plausible_speed"]),
    )
    outlier_mask, outlier_summary = detect_outliers(
        df_with_nan,
        thresholds=outlier_thresholds,
        rolling_window_steps=int(out_cfg["rolling_window_steps"]),
        rolling_z_threshold=float(out_cfg["rolling_z_threshold"]),
        rolling_min_periods=int(out_cfg["rolling_min_periods"]),
    )

    # 6. Temporal features (strictly point-in-time at t).
    ts_cfg = p_cfg["timestamps"]
    temporal_df = extract_temporal_features(
        timestamps,
        am_peak_hours=ts_cfg["am_peak_hours"],
        pm_peak_hours=ts_cfg["pm_peak_hours"],
        sampling_interval_minutes=measured_interval_min,
    )

    # 7. Fit scaler on OBSERVED TRAINING values only (no imputed, no val/test).
    norm_cfg = p_cfg["normalization"]
    scaler = TrafficScaler(
        method=norm_cfg["method"],
        scope=norm_cfg["scope"],
        epsilon=float(norm_cfg["epsilon"]),
    )
    scaler.fit(
        train_values=df_with_nan.iloc[train_start:train_end].to_numpy(dtype=np.float64),
        train_observed_mask=observed_mask[train_start:train_end],
    )
    scaler_path = scaler.save_json(out_dir / "scaler.json")

    # Apply fitted scaler to causally imputed speeds (NaN remains for gaps > max_ffill_gap).
    speed_scaled = scaler.transform(df_imputed.to_numpy(dtype=np.float64)).astype(np.float32)

    # 8. Assemble sequence feature tensor: (time, sensors, features).
    feature_tensor = build_sequence_feature_tensor(
        speed_scaled=speed_scaled,
        observed_mask=observed_mask,
        temporal_df=temporal_df,
    )

    # 9. Validate window geometry inside each chronological split (on-the-fly, not materialized).
    seq_cfg = p_cfg["sequence"]
    horizon_spec = HorizonSpec.from_minutes(
        horizons_minutes=seq_cfg["forecast_horizons_minutes"],
        sampling_interval_minutes=measured_interval_min,
    )
    input_steps = int(seq_cfg["input_steps"])

    split_metadata: dict[str, Any] = {}
    saved_files: list[Path] = [validation_path, scaler_path]

    ts_strings = timestamps.strftime("%Y-%m-%dT%H:%M:%S").to_numpy(dtype="U19")
    ts_path = out_dir / "timestamps.npy"
    np.save(ts_path, ts_strings)
    saved_files.append(ts_path)

    sensors_path = out_dir / "sensor_ids.json"
    sensors_path.write_text(json.dumps(sensor_ids, indent=2), encoding="utf-8")
    saved_files.append(sensors_path)

    for split_name, (start, end) in split_ranges.items():
        feat_split = feature_tensor[start:end]
        tgt_split = targets_raw[start:end]
        obs_split = observed_mask[start:end]
        imp_split = imputed_mask[start:end]
        out_split = outlier_mask[start:end]
        ts_split = ts_strings[start:end]

        f_path = out_dir / f"features_{split_name}.npy"
        t_path = out_dir / f"targets_raw_{split_name}.npy"
        o_path = out_dir / f"observed_mask_{split_name}.npy"
        i_path = out_dir / f"imputed_mask_{split_name}.npy"
        x_path = out_dir / f"outlier_mask_{split_name}.npy"

        np.save(f_path, feat_split)
        np.save(t_path, tgt_split)
        np.save(o_path, obs_split)
        np.save(i_path, imp_split)
        np.save(x_path, out_split)
        saved_files.extend([f_path, t_path, o_path, i_path, x_path])

        # Verify on-the-fly window count without materializing all windows.
        window_ds = TrafficWindowDataset(
            features=feat_split,
            targets_raw=tgt_split,
            observed_mask=obs_split,
            timestamps=ts_split,
            sensor_ids=sensor_ids,
            input_steps=input_steps,
            horizon_steps=horizon_spec.max_horizon_steps,
        )
        split_metadata[split_name] = {
            "start_index": int(start),
            "end_index_exclusive": int(end),
            "n_rows": int(end - start),
            "start_timestamp": str(timestamps[start]),
            "end_timestamp": str(timestamps[end - 1]),
            "feature_shape": list(feat_split.shape),
            "target_shape": list(tgt_split.shape),
            "n_windows": int(len(window_ds)),
        }

    runtime_sec = time.perf_counter() - t0
    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    artifact_hashes = {
        path.name: _sha256_file(path) for path in sorted(saved_files)
    }

    manifest: dict[str, Any] = {
        "dataset": ds_name,
        "input_shape": [int(raw_df.shape[0]), int(raw_df.shape[1])],
        "sensor_count": int(len(sensor_ids)),
        "sensors_dropped": 0,
        "sensor_order_preserved": True,
        "feature_names": list(SEQUENCE_FEATURE_NAMES),
        "feature_dtype": "float32",
        "sequence": {
            "input_steps": input_steps,
            "horizon_spec": horizon_spec.to_dict(),
        },
        "splits": split_metadata,
        "validation_summary": {
            "valid": validation_report["valid"],
            "issues": validation_report["issues"],
            "measured_interval_minutes": measured_interval_min,
            "is_timezone_naive": validation_report["timestamp_checks"]["is_timezone_naive"],
        },
        "missing_audit": missing_audit,
        "outlier_summary": outlier_summary,
        "scaler": scaler.to_dict(),
        "preprocessing_config": p_cfg,
        "artifact_sha256_local": artifact_hashes,
        "performance": {
            "runtime_seconds": round(runtime_sec, 4),
            "peak_memory_mb": round(peak_mem_bytes / (1024 * 1024), 2),
        },
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    logger.info(
        "Phase 2 pipeline complete for %s in %.2fs (peak mem %.2f MB) -> %s",
        ds_name,
        runtime_sec,
        manifest["performance"]["peak_memory_mb"],
        out_dir,
    )
    return manifest


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    manifest = run_preprocessing_pipeline()
    print(f"Dataset: {manifest['dataset']}")
    print(f"Input shape: {manifest['input_shape']}")
    print(f"Features: {manifest['feature_names']}")
    print(f"Runtime: {manifest['performance']['runtime_seconds']}s")
    print(f"Peak memory: {manifest['performance']['peak_memory_mb']} MB")


if __name__ == "__main__":
    main()
