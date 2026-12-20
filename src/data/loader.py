"""Safe data loading utilities for Urban Intelligence (Phase 1)."""

from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.config import get_dataset_config, get_project_paths, load_config


def get_dataset_filepath(
    dataset_name: str,
    config: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> Path:
    """Return the expected raw file path for a configured dataset."""
    cfg = config if config is not None else load_config()
    paths = get_project_paths(cfg, base_dir=base_dir)
    dataset_cfg = get_dataset_config(dataset_name, config=cfg)
    return paths["raw_dir"] / dataset_cfg["filename"]


def dataset_exists(
    dataset_name: str,
    config: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> bool:
    """Check whether a dataset's raw HDF5 file exists and is non-empty."""
    path = get_dataset_filepath(dataset_name, config=config, base_dir=base_dir)
    return path.is_file() and path.stat().st_size > 0


def list_available_datasets(
    config: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Report presence and file size for every dataset defined in config.yaml."""
    cfg = config if config is not None else load_config()
    status: dict[str, dict[str, Any]] = {}
    for key, ds_cfg in cfg["datasets"].items():
        path = get_dataset_filepath(key, config=cfg, base_dir=base_dir)
        exists = path.is_file()
        status[key] = {
            "name": ds_cfg.get("name", key),
            "path": path,
            "exists": exists,
            "size_bytes": path.stat().st_size if exists else 0,
        }
    return status


def load_traffic_hdf5(
    dataset_name: str,
    config: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
    key: str | None = None,
) -> pd.DataFrame:
    """Load a raw traffic HDF5 dataset into a pandas DataFrame.

    Args:
        dataset_name: Dataset key in config.yaml (e.g. 'metr-la' or 'pems-bay').
        config: Optional pre-loaded config dictionary.
        base_dir: Optional base directory override for path resolution.
        key: Optional HDF5 key override; defaults to config value if set.

    Returns:
        DataFrame with raw traffic readings (unchanged from disk).

    Raises:
        FileNotFoundError: If the dataset file is not present.
        ValueError: If the file is empty, not a valid HDF5 file, or missing
            the expected key.
    """
    cfg = config if config is not None else load_config()
    ds_cfg = get_dataset_config(dataset_name, config=cfg)
    path = get_dataset_filepath(dataset_name, config=cfg, base_dir=base_dir)

    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found for '{dataset_name}': {path}. "
            f"Run data acquisition or place '{ds_cfg['filename']}' in {path.parent}."
        )

    if path.stat().st_size == 0:
        raise ValueError(f"Dataset file is empty: {path}")

    hdf_key = key if key is not None else ds_cfg.get("hdf5_key")
    try:
        if hdf_key is not None:
            return pd.read_hdf(path, key=hdf_key)
        return pd.read_hdf(path)
    except KeyError as exc:
        raise ValueError(
            f"Expected HDF5 key '{hdf_key}' not found in {path}: {exc}"
        ) from exc
    except Exception as exc:
        raise ValueError(f"Failed to read HDF5 file {path}: {exc}") from exc
