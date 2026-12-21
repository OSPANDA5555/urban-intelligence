"""Tests for audit tamper detection and metric reproduction."""

from pathlib import Path

import numpy as np
import pytest

from src.models.artifacts.model_registry import load_model_artifact, save_model_artifact
from src.models.baseline.linear_regression import LinearRegressionModel
from src.models.evaluation.metrics import compute_masked_metrics


def test_audit_detects_tampered_artifact_and_reproduces_metrics(tmp_path: Path):
    X = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 5.0]], dtype=np.float32)
    y = np.array([5.0, 8.0, 11.0, 14.0], dtype=np.float32)
    lr = LinearRegressionModel().fit(X, y)
    rec = compute_masked_metrics(y, lr.predict(X))
    art_path, meta_path = save_model_artifact("linear_regression", lr, 15, tmp_path, {"val_metrics": rec})

    loaded, _ = load_model_artifact(meta_path, tmp_path)
    aud = compute_masked_metrics(y, loaded.predict(X))
    assert abs(aud["mae"] - rec["mae"]) < 1e-6

    art_path.write_text(art_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 verification FAILED"):
        load_model_artifact(meta_path, tmp_path)
