"""Configuration and path resolution utilities for Urban Intelligence."""

from pathlib import Path
from typing import Any

import yaml

# Resolve repository root relative to this module (src/utils/config.py -> repo root).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

REQUIRED_TOP_LEVEL_KEYS = ("project", "paths", "datasets", "acquisition")
REQUIRED_PATH_KEYS = (
    "data_dir",
    "raw_dir",
    "processed_dir",
    "external_dir",
    "docs_dir",
    "notebooks_dir",
)


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the YAML configuration file.

    Args:
        config_path: Optional override path to config.yaml. Defaults to
            configs/config.yaml at the repository root.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        ValueError: If the YAML is invalid or missing required keys.
    """
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"Configuration file must contain a YAML mapping: {path}")

    missing_top = [k for k in REQUIRED_TOP_LEVEL_KEYS if k not in data]
    if missing_top:
        raise ValueError(
            f"Configuration is missing required top-level keys: {missing_top}"
        )

    missing_paths = [k for k in REQUIRED_PATH_KEYS if k not in data["paths"]]
    if missing_paths:
        raise ValueError(
            f"Configuration 'paths' section is missing required keys: {missing_paths}"
        )

    if not isinstance(data["datasets"], dict) or not data["datasets"]:
        raise ValueError("Configuration 'datasets' must be a non-empty mapping.")

    return data


def resolve_path(
    relative_or_abs: str | Path,
    base_dir: str | Path | None = None,
) -> Path:
    """Resolve a configured path against base_dir (defaults to PROJECT_ROOT)."""
    candidate = Path(relative_or_abs)
    if candidate.is_absolute():
        return candidate
    root = Path(base_dir) if base_dir is not None else PROJECT_ROOT
    return root / candidate


def get_project_paths(
    config: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Return all configured project directory paths as Path objects."""
    cfg = config if config is not None else load_config()
    return {
        key: resolve_path(value, base_dir=base_dir)
        for key, value in cfg["paths"].items()
    }


def get_dataset_config(
    dataset_name: str,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the configuration entry for a given dataset key (e.g. 'metr-la')."""
    cfg = config if config is not None else load_config()
    key = dataset_name.lower()
    datasets = cfg["datasets"]
    if key not in datasets:
        available = ", ".join(sorted(datasets.keys()))
        raise KeyError(
            f"Unknown dataset '{dataset_name}'. Available datasets: {available}"
        )
    return datasets[key]
