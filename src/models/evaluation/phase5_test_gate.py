"""One-shot Phase 5 test-set gate (refuses without frozen selection or on re-run)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _canonical_sha256(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def freeze_phase5_selection(
    selection: dict[str, Any],
    dataset_fingerprint: str,
    output_path: str | Path,
) -> dict[str, Any]:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "phase": "phase_5",
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "dataset_fingerprint": dataset_fingerprint,
        "test_set_reuse_disclosure": (
            "The METR-LA test split was evaluated once in Phase 3 and once in Phase 4 "
            "for reporting only (never tuned on). Numbers may be slightly optimistic."
        ),
        "selection": selection,
    }
    record = {"selection_sha256": _canonical_sha256(payload), **payload}
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def verify_phase5_test_gate(
    frozen_path: str | Path,
    test_results_path: str | Path,
) -> dict[str, Any]:
    res = Path(test_results_path)
    if res.is_file():
        raise RuntimeError(
            f"Phase 5 test gate BLOCKED: test results already exist at {res}. "
            "Phase 5 test evaluation is strictly one-shot."
        )
    fp = Path(frozen_path)
    if not fp.is_file():
        raise FileNotFoundError(
            f"Phase 5 test gate BLOCKED: frozen selection not found at {fp}."
        )
    record = json.loads(fp.read_text(encoding="utf-8"))
    stored = record.get("selection_sha256")
    payload = {k: v for k, v in record.items() if k != "selection_sha256"}
    if stored != _canonical_sha256(payload):
        raise ValueError(f"Phase 5 test gate BLOCKED: frozen selection hash mismatch in {fp}.")
    return record
