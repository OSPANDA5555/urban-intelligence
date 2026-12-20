"""Tests for chronological splitting and end-to-end reproducibility."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.loader import get_dataset_filepath
from src.preprocessing.cleaning import compute_chronological_splits, run_preprocessing_pipeline
from src.utils.preprocessing_config import load_preprocessing_config


def _make_synthetic_df(n_rows: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    idx = pd.date_range("2020-01-01", periods=n_rows, freq="5min")
    vals = rng.uniform(35.0, 68.0, size=(n_rows, 4))
    vals[5, 0] = 0.0
    vals[6, 0] = 0.0
    return pd.DataFrame(vals, index=idx, columns=["s0", "s1", "s2", "s3"])


def _tmp_config() -> dict:
    return {
        "project": {"name": "urban-intelligence", "phase": 2},
        "paths": {
            "data_dir": "data",
            "raw_dir": "data/raw",
            "sensor_graph_dir": "data/raw/sensor_graph",
            "processed_dir": "data/processed",
            "external_dir": "data/external",
            "docs_dir": "docs",
            "notebooks_dir": "notebooks",
        },
        "datasets": {
            "metr-la": {"name": "METR-LA", "filename": "metr-la.h5", "hdf5_key": "df", "expected_shape": None}
        },
        "acquisition": {"timeout_seconds": 10, "chunk_size_bytes": 1024, "checksum_report": "docs/checksums.md"},
    }


def test_chronological_splits_no_overlap():
    splits = compute_chronological_splits(100, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)
    assert splits["train"] == (0, 70)
    assert splits["val"] == (70, 85)
    assert splits["test"] == (85, 100)


def test_chronological_splits_dcrnn_ratios():
    splits = compute_chronological_splits(100, train_ratio=0.70, val_ratio=0.10, test_ratio=0.20)
    assert splits["train"] == (0, 70)
    assert splits["val"] == (70, 80)
    assert splits["test"] == (80, 100)


def test_pipeline_reproducibility_identical_hashes(tmp_path: Path):
    """Two runs on identical data must produce identical artifact SHA-256 hashes."""
    df = _make_synthetic_df(200)
    p_cfg = load_preprocessing_config()
    cfg = _tmp_config()

    run1_dir = tmp_path / "run1"
    run2_dir = tmp_path / "run2"
    m1 = run_preprocessing_pipeline("metr-la", config=cfg, preprocessing_cfg=p_cfg, base_dir=run1_dir, raw_df_override=df)
    m2 = run_preprocessing_pipeline("metr-la", config=cfg, preprocessing_cfg=p_cfg, base_dir=run2_dir, raw_df_override=df)

    assert m1["artifact_sha256_local"] == m2["artifact_sha256_local"]
    assert m1["sensors_dropped"] == 0
    assert m1["sensor_order_preserved"] is True


_REAL_METR_LA = get_dataset_filepath("metr-la")


@pytest.mark.skipif(not _REAL_METR_LA.is_file(), reason="Real METR-LA dataset not present")
def test_real_metr_la_processed_manifest_if_present():
    from src.utils.config import get_project_paths
    import json

    manifest_path = get_project_paths()["processed_dir"] / "metr-la" / "manifest.json"
    if not manifest_path.is_file():
        pytest.skip("Processed METR-LA manifest not generated yet")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["sensor_count"] == 207
    assert manifest["sensors_dropped"] == 0
    assert manifest["sensor_order_preserved"] is True
