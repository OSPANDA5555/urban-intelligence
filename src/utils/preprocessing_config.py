"""Utilities for loading Phase 2 preprocessing parameters.

All filesystem paths continue to come exclusively from configs/config.yaml
via src.utils.config. This module only loads configs/preprocessing.yaml.
"""

from pathlib import Path
from typing import Any

import yaml

from src.utils.config import PROJECT_ROOT

DEFAULT_PREPROCESSING_CONFIG_PATH = PROJECT_ROOT / "configs" / "preprocessing.yaml"

REQUIRED_SECTIONS = (
    "dataset",
    "validation",
    "missing_values",
    "outliers",
    "timestamps",
    "features",
    "sequence",
    "split",
    "normalization",
)


def load_preprocessing_config(
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load and validate configs/preprocessing.yaml."""
    path = (
        Path(config_path)
        if config_path is not None
        else DEFAULT_PREPROCESSING_CONFIG_PATH
    )
    if not path.is_file():
        raise FileNotFoundError(f"Preprocessing config not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"Preprocessing config must be a YAML mapping: {path}")

    missing = [section for section in REQUIRED_SECTIONS if section not in data]
    if missing:
        raise ValueError(
            f"Preprocessing config is missing required sections: {missing}"
        )

    split = data["split"]
    ratio_sum = (
        float(split["train_ratio"])
        + float(split["val_ratio"])
        + float(split["test_ratio"])
    )
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {ratio_sum:.6f}"
        )

    method = data["normalization"]["method"]
    if method not in ("standard", "minmax"):
        raise ValueError(
            f"normalization.method must be 'standard' or 'minmax', got '{method}'"
        )

    scope = data["normalization"]["scope"]
    if scope not in ("global", "per_sensor"):
        raise ValueError(
            f"normalization.scope must be 'global' or 'per_sensor', got '{scope}'"
        )

    return data


def minutes_to_steps(minutes: float, sampling_interval_minutes: float) -> int:
    """Convert a duration in minutes to an exact integer number of steps."""
    if sampling_interval_minutes <= 0:
        raise ValueError(
            f"Sampling interval must be positive, got {sampling_interval_minutes}"
        )
    exact = minutes / sampling_interval_minutes
    rounded = round(exact)
    if abs(exact - rounded) > 1e-6 or rounded < 1:
        raise ValueError(
            f"Duration {minutes} min is not a positive integer multiple of "
            f"sampling interval {sampling_interval_minutes} min (got {exact})."
        )
    return int(rounded)
