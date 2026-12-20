"""Tests for Urban Intelligence Phase 1 foundation.

These tests pass on a clean checkout without the real datasets present by using
tmp_path fixtures with tiny synthetic files. Tests requiring real data are
skipped via pytest.mark.skipif when the dataset files are absent.
"""

from pathlib import Path

import pandas as pd
import pytest

from src.data.acquisition import compute_sha256, validate_hdf5_file, validate_non_empty_file
from src.data.loader import (
    dataset_exists,
    get_dataset_filepath,
    list_available_datasets,
    load_traffic_hdf5,
)
from src.utils.config import (
    PROJECT_ROOT,
    get_dataset_config,
    get_project_paths,
    load_config,
)


def _write_sample_config(base_dir: Path, raw_dir_rel: str = "data/raw") -> dict:
    """Create a minimal in-memory config dictionary pointing at tmp_path."""
    raw_dir = base_dir / raw_dir_rel
    raw_dir.mkdir(parents=True, exist_ok=True)
    return {
        "project": {"name": "urban-intelligence", "phase": 1},
        "paths": {
            "data_dir": "data",
            "raw_dir": raw_dir_rel,
            "sensor_graph_dir": "data/raw/sensor_graph",
            "processed_dir": "data/processed",
            "external_dir": "data/external",
            "docs_dir": "docs",
            "notebooks_dir": "notebooks",
        },
        "datasets": {
            "metr-la": {
                "name": "METR-LA",
                "filename": "metr-la.h5",
                "hdf5_key": None,
                "expected_shape": None,
            },
            "pems-bay": {
                "name": "PEMS-BAY",
                "filename": "pems-bay.h5",
                "hdf5_key": None,
                "expected_shape": None,
            },
        },
        "acquisition": {
            "timeout_seconds": 10,
            "chunk_size_bytes": 1024,
            "checksum_report": "docs/checksums.md",
        },
    }


def test_project_directories_exist():
    """Required Phase 1 project directories must exist."""
    expected = [
        "data/raw",
        "data/processed",
        "data/external",
        "notebooks",
        "src/data",
        "src/preprocessing",
        "src/features",
        "src/models",
        "src/utils",
        "tests",
        "configs",
        "docs",
    ]
    for rel in expected:
        assert (PROJECT_ROOT / rel).is_dir(), f"Missing directory: {rel}"


def test_config_loads_with_required_keys():
    """configs/config.yaml must load cleanly and define all required sections."""
    cfg = load_config()
    for key in ("project", "paths", "datasets", "acquisition"):
        assert key in cfg

    assert "metr-la" in cfg["datasets"]
    assert "pems-bay" in cfg["datasets"]

    paths = get_project_paths(cfg)
    assert paths["raw_dir"] == PROJECT_ROOT / cfg["paths"]["raw_dir"]
    assert get_dataset_config("metr-la", cfg)["filename"] == "metr-la.h5"
    assert get_dataset_config("pems-bay", cfg)["filename"] == "pems-bay.h5"


def test_load_config_invalid_path_raises(tmp_path: Path):
    """Loading a non-existent config file must raise FileNotFoundError."""
    missing = tmp_path / "does_not_exist.yaml"
    with pytest.raises(FileNotFoundError, match="Configuration file not found"):
        load_config(missing)


def test_load_config_missing_keys_raises(tmp_path: Path):
    """Loading an incomplete config YAML must raise ValueError."""
    bad_cfg = tmp_path / "bad_config.yaml"
    bad_cfg.write_text("project:\n  name: test\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required top-level keys"):
        load_config(bad_cfg)


def test_dataset_detection_with_tmp_file(tmp_path: Path):
    """Dataset detection should reflect presence and non-empty status."""
    cfg = _write_sample_config(tmp_path)
    assert not dataset_exists("metr-la", config=cfg, base_dir=tmp_path)

    fake_h5 = get_dataset_filepath("metr-la", config=cfg, base_dir=tmp_path)
    df = pd.DataFrame(
        {"s1": [60.0, 62.5], "s2": [55.0, 58.0]},
        index=pd.date_range("2020-01-01", periods=2, freq="5min"),
    )
    df.to_hdf(fake_h5, key="df")

    assert dataset_exists("metr-la", config=cfg, base_dir=tmp_path)
    assert not dataset_exists("pems-bay", config=cfg, base_dir=tmp_path)

    status = list_available_datasets(config=cfg, base_dir=tmp_path)
    assert status["metr-la"]["exists"] is True
    assert status["metr-la"]["size_bytes"] > 0
    assert status["pems-bay"]["exists"] is False


def test_load_traffic_hdf5_missing_file_raises(tmp_path: Path):
    """Loading a missing dataset must raise FileNotFoundError with clear message."""
    cfg = _write_sample_config(tmp_path)
    with pytest.raises(FileNotFoundError, match="Dataset file not found"):
        load_traffic_hdf5("metr-la", config=cfg, base_dir=tmp_path)


def test_load_traffic_hdf5_invalid_dataset_name_raises(tmp_path: Path):
    """Requesting an unknown dataset name must raise KeyError."""
    cfg = _write_sample_config(tmp_path)
    with pytest.raises(KeyError, match="Unknown dataset"):
        load_traffic_hdf5("unknown-city", config=cfg, base_dir=tmp_path)


def test_load_traffic_hdf5_empty_file_raises(tmp_path: Path):
    """Loading a zero-byte file must raise ValueError."""
    cfg = _write_sample_config(tmp_path)
    empty_file = get_dataset_filepath("metr-la", config=cfg, base_dir=tmp_path)
    empty_file.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        load_traffic_hdf5("metr-la", config=cfg, base_dir=tmp_path)


def test_validate_hdf5_and_roundtrip(tmp_path: Path):
    """validate_hdf5_file should accept valid HDF5 and catch key/shape mismatches."""
    h5_path = tmp_path / "sample.h5"
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    df.to_hdf(h5_path, key="df")

    ok = validate_hdf5_file(h5_path, expected_key="df", expected_shape=[3, 2])
    assert ok["valid"] is True
    assert ok["shape"] == [3, 2]

    bad_key = validate_hdf5_file(h5_path, expected_key="wrong")
    assert bad_key["valid"] is False
    assert "Expected key" in bad_key["error"]

    bad_shape = validate_hdf5_file(h5_path, expected_key="df", expected_shape=[10, 2])
    assert bad_shape["valid"] is False
    assert "Shape mismatch" in bad_shape["error"]

    digest = compute_sha256(h5_path)
    assert len(digest) == 64


def test_validate_non_empty_file(tmp_path: Path):
    """validate_non_empty_file should reject missing and zero-byte files."""
    assert validate_non_empty_file(tmp_path / "nope.csv")["valid"] is False
    empty = tmp_path / "empty.csv"
    empty.write_bytes(b"")
    assert validate_non_empty_file(empty)["valid"] is False
    ok_file = tmp_path / "ok.csv"
    ok_file.write_text("col\n1\n", encoding="utf-8")
    assert validate_non_empty_file(ok_file)["valid"] is True


_REAL_METR_LA = get_dataset_filepath("metr-la")
_REAL_PEMS_BAY = get_dataset_filepath("pems-bay")


@pytest.mark.skipif(not _REAL_METR_LA.is_file(), reason="Real METR-LA dataset not present")
def test_real_metr_la_loads():
    df = load_traffic_hdf5("metr-la")
    assert not df.empty


@pytest.mark.skipif(not _REAL_PEMS_BAY.is_file(), reason="Real PEMS-BAY dataset not present")
def test_real_pems_bay_loads():
    df = load_traffic_hdf5("pems-bay")
    assert not df.empty
