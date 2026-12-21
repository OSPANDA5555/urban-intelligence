"""Tests for model registry SHA-256 verification and tamper detection."""

from pathlib import Path

import numpy as np
import pytest

from src.models.artifacts.model_registry import load_model_artifact, save_model_artifact
from src.models.baseline.linear_regression import LinearRegressionModel
from src.models.baseline.xgboost_model import XGBoostModel


def test_save_load_linear_regression_and_metadata(tmp_path: Path):
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    y = np.array([3.0, 7.0, 11.0], dtype=np.float32)
    lr = LinearRegressionModel().fit(X, y)

    art_path, meta_path = save_model_artifact(
        model_name="linear_regression",
        model_obj=lr,
        horizon_minutes=15,
        models_root=tmp_path,
        metadata={"feature_names": ["f0", "f1"]},
    )
    assert art_path.is_file()
    loaded, meta = load_model_artifact(meta_path, models_root=tmp_path)
    assert meta["horizon_minutes"] == 15
    assert np.allclose(loaded.predict(X), lr.predict(X))


def test_tampered_artifact_fails_sha256_check(tmp_path: Path):
    X = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
    y = np.array([2.0, 4.0, 6.0], dtype=np.float32)
    lr = LinearRegressionModel().fit(X, y)
    art_path, meta_path = save_model_artifact(
        model_name="linear_regression",
        model_obj=lr,
        horizon_minutes=30,
        models_root=tmp_path,
        metadata={},
    )
    # Tamper with saved artifact bytes.
    art_path.write_text(art_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 verification FAILED"):
        load_model_artifact(meta_path, models_root=tmp_path)


def test_xgboost_native_json_roundtrip(tmp_path: Path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3)).astype(np.float32)
    y = (X[:, 0] * 2.0 + 10.0).astype(np.float32)
    xm = XGBoostModel(n_estimators=10, max_depth=3, early_stopping_rounds=None, n_jobs=1).fit(X, y)
    art_path, meta_path = save_model_artifact(
        model_name="xgboost",
        model_obj=xm,
        horizon_minutes=15,
        models_root=tmp_path,
        metadata={},
    )
    assert art_path.suffix == ".json"
    loaded, _ = load_model_artifact(meta_path, models_root=tmp_path)
    assert np.allclose(loaded.predict(X), xm.predict(X), atol=1e-4)
