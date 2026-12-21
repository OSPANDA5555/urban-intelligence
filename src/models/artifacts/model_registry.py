"""Model artifact persistence and SHA-256 verification registry."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import xgboost as xgb

from src.models.baseline.historical_average import HistoricalAverageBaseline
from src.models.baseline.linear_regression import LinearRegressionModel
from src.models.baseline.persistence import PersistenceBaseline

logger = logging.getLogger(__name__)


def compute_file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_within_models_dir(target: Path, models_root: Path) -> None:
    resolved_target = target.resolve()
    resolved_root = models_root.resolve()
    if resolved_root not in resolved_target.parents and resolved_target != resolved_root:
        raise ValueError(
            f"Security error: artifact path {resolved_target} is outside models_dir {resolved_root}"
        )


def save_model_artifact(
    model_name: str,
    model_obj: Any,
    horizon_minutes: int,
    models_root: str | Path,
    metadata: dict[str, Any],
) -> tuple[Path, Path]:
    """Save a model artifact and its metadata JSON (including SHA-256)."""
    root = Path(models_root)
    model_dir = root / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{model_name}_h{horizon_minutes}m"

    if model_name == "xgboost":
        artifact_path = model_dir / f"{stem}.json"
        model_obj.save_native(artifact_path)
        serialization_format = "xgboost_json"
    elif model_name in ("persistence", "historical_average", "linear_regression"):
        artifact_path = model_dir / f"{stem}.json"
        artifact_path.write_text(json.dumps(model_obj.to_dict(), indent=2), encoding="utf-8")
        serialization_format = "json"
    elif model_name in ("random_forest", "hist_gradient_boosting"):
        artifact_path = model_dir / f"{stem}.joblib"
        joblib.dump(model_obj.estimator, artifact_path, compress=3)
        serialization_format = "joblib_local"
    else:
        raise ValueError(f"Unsupported model_name for saving: {model_name}")

    _ensure_within_models_dir(artifact_path, root)
    sha256 = compute_file_sha256(artifact_path)
    size_bytes = artifact_path.stat().st_size

    meta = {
        "model_name": model_name,
        "horizon_minutes": int(horizon_minutes),
        "saved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "artifact_filename": artifact_path.name,
        "serialization_format": serialization_format,
        "artifact_size_bytes": int(size_bytes),
        "artifact_sha256": sha256,
        **metadata,
    }
    meta_path = model_dir / f"{stem}_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    logger.info(
        "Saved artifact %s (%d bytes, sha256=%s...)",
        artifact_path,
        size_bytes,
        sha256[:12],
    )
    return artifact_path, meta_path


def load_model_artifact(
    metadata_path: str | Path,
    models_root: str | Path,
) -> tuple[Any, dict[str, Any]]:
    """Verify SHA-256 and path confinement, then load a locally saved model artifact."""
    root = Path(models_root)
    meta_path = Path(metadata_path)
    _ensure_within_models_dir(meta_path, root)
    if not meta_path.is_file():
        raise FileNotFoundError(f"Artifact metadata not found: {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    artifact_path = meta_path.parent / meta["artifact_filename"]
    _ensure_within_models_dir(artifact_path, root)
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {artifact_path}")

    actual_sha = compute_file_sha256(artifact_path)
    expected_sha = meta["artifact_sha256"]
    if actual_sha != expected_sha:
        raise ValueError(
            f"Artifact SHA-256 verification FAILED for {artifact_path}: "
            f"expected {expected_sha}, got {actual_sha}"
        )

    model_name = meta["model_name"]
    if model_name == "persistence":
        obj = PersistenceBaseline.from_dict(json.loads(artifact_path.read_text(encoding="utf-8")))
    elif model_name == "historical_average":
        obj = HistoricalAverageBaseline.from_dict(json.loads(artifact_path.read_text(encoding="utf-8")))
    elif model_name == "linear_regression":
        obj = LinearRegressionModel.from_dict(json.loads(artifact_path.read_text(encoding="utf-8")))
    elif model_name == "xgboost":
        booster = xgb.XGBRegressor()
        booster.load_model(str(artifact_path))
        obj = booster
    elif model_name in ("random_forest", "hist_gradient_boosting"):
        obj = joblib.load(artifact_path)
    else:
        raise ValueError(f"Unsupported model_name for loading: {model_name}")

    return obj, meta
