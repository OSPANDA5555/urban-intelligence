"""Safe data loading utilities for Urban Intelligence (Phase 1).

Note on legacy HDF5 compatibility:
    The upstream DCRNN `metr-la.h5` and `pems-bay.h5` files were written with
    pandas 0.15.2 and store HDF5 attributes such as `pandas_type` as raw bytes
    (e.g. `b'frame'`). Under pandas 3.x, `pd.read_hdf` raises
    `TypeError: a bytes-like object is required, not 'str'`.

    Raw files are kept completely unchanged. When `pd.read_hdf` fails with that
    specific TypeError, `load_hdf5_dataframe` falls back to reading the exact
    same HDF5 group arrays read-only via PyTables (`tables`).
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tables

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


def _decode_labels(values: np.ndarray) -> list[str]:
    """Decode byte-string HDF5 column labels to UTF-8 strings if needed."""
    if values.dtype.kind == "S":
        return [v.decode("utf-8") for v in values]
    return [str(v) for v in values]


def read_legacy_pandas_hdf5(
    file_path: Path,
    key: str | None = None,
) -> tuple[pd.DataFrame, str, list[str]]:
    """Read a legacy pandas 0.15.x HDF5 DataFrame read-only via PyTables.

    Returns (dataframe, selected_key, all_top_level_keys).
    """
    with tables.open_file(file_path, mode="r") as h5:
        available_keys = [
            f"/{node._v_name}"
            for node in h5.list_nodes("/")
            if isinstance(node, tables.Group)
        ]
        if not available_keys:
            raise ValueError(f"No HDF5 groups found in {file_path}")

        if key is not None:
            selected_key = key if key.startswith("/") else f"/{key}"
            if selected_key not in available_keys:
                raise ValueError(
                    f"Expected HDF5 key '{selected_key}' not found in {file_path}. "
                    f"Available keys: {available_keys}"
                )
        else:
            selected_key = available_keys[0]

        grp = h5.get_node(selected_key)
        axis0 = grp.axis0.read()
        axis1 = grp.axis1.read()
        values = grp.block0_values.read()

        columns = _decode_labels(axis0)
        # pandas 0.15.x stores DatetimeIndex as int64 nanoseconds since epoch.
        if axis1.dtype == np.int64 and axis1.size > 0 and axis1[0] > 10**15:
            index = pd.to_datetime(axis1, unit="ns")
        else:
            index = pd.Index(axis1)

        df = pd.DataFrame(values, index=index, columns=columns)
        return df, selected_key, available_keys


def read_hdf5_dataframe(
    file_path: Path,
    key: str | None = None,
) -> pd.DataFrame:
    """Read a DataFrame from HDF5 using pd.read_hdf with legacy fallback."""
    try:
        if key is not None:
            return pd.read_hdf(file_path, key=key)
        return pd.read_hdf(file_path)
    except TypeError as exc:
        if "bytes-like object is required" in str(exc):
            df, _, _ = read_legacy_pandas_hdf5(file_path, key=key)
            return df
        raise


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
        return read_hdf5_dataframe(path, key=hdf_key)
    except KeyError as exc:
        raise ValueError(
            f"Expected HDF5 key '{hdf_key}' not found in {path}: {exc}"
        ) from exc
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to read HDF5 file {path}: {exc}") from exc
