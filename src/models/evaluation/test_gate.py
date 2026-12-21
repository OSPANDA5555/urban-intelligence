"""One-shot test-set gate enforcing validation-only model selection."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _canonical_sha256(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def freeze_selected_configs(
    selected_models: dict[str, Any],
    dataset_fingerprint: str,
    output_path: str | Path,
) -> dict[str, Any]:
    """Persist validation-selected model configs with an integrity SHA-256 hash."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "dataset_fingerprint": dataset_fingerprint,
        "selected_models": selected_models,
    }
    config_hash = _canonical_sha256(payload)
    record = {
        "config_sha256": config_hash,
        **payload,
    }
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def verify_frozen_config(frozen_path: str | Path) -> dict[str, Any]:
    """Load and verify the SHA-256 hash of frozen_configs.json."""
    path = Path(frozen_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Test gate BLOCKED: frozen config file not found at {path}. "
            "Complete validation-based selection and freeze configs first."
        )

    record = json.loads(path.read_text(encoding="utf-8"))
    stored_hash = record.get("config_sha256")
    payload = {k: v for k, v in record.items() if k != "config_sha256"}
    computed_hash = _canonical_sha256(payload)
    if stored_hash != computed_hash:
        raise ValueError(
            f"Test gate BLOCKED: frozen config hash mismatch "
            f"(stored={stored_hash}, computed={computed_hash})."
        )
    return record


def check_test_gate_before_run(
    frozen_path: str | Path,
    test_results_path: str | Path,
) -> dict[str, Any]:
    """Refuse to run test evaluation if frozen config is missing/invalid or test results already exist."""
    results_path = Path(test_results_path)
    if results_path.is_file():
        raise RuntimeError(
            f"Test gate BLOCKED: test results already exist at {results_path}. "
            "Test evaluation is strictly one-shot and may not be re-run."
        )
    return verify_frozen_config(frozen_path)
