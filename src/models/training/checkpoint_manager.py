"""Safe PyTorch state_dict checkpoint saving and SHA-256 verified loading."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_within_root(target: Path, root: Path) -> None:
    resolved_target = target.resolve()
    resolved_root = root.resolve()
    if resolved_root not in resolved_target.parents and resolved_target != resolved_root:
        raise ValueError(
            f"Security error: checkpoint path {resolved_target} is outside {resolved_root}"
        )


def save_checkpoint(
    model_name: str,
    run_id: str,
    model: nn.Module,
    dl_models_root: str | Path,
    metadata: dict[str, Any],
) -> tuple[Path, Path]:
    """Save `model.state_dict()` plus metadata JSON containing its SHA-256."""
    root = Path(dl_models_root)
    out_dir = root / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = out_dir / f"{run_id}.pt"
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(cpu_state, ckpt_path)
    _ensure_within_root(ckpt_path, root)

    sha256 = _sha256_file(ckpt_path)
    meta = {
        "model_name": model_name,
        "run_id": run_id,
        "saved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "checkpoint_filename": ckpt_path.name,
        "checkpoint_size_bytes": int(ckpt_path.stat().st_size),
        "checkpoint_sha256": sha256,
        **metadata,
    }
    meta_path = out_dir / f"{run_id}_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    logger.info(
        "Saved checkpoint %s (%d bytes, sha256=%s...)",
        ckpt_path,
        meta["checkpoint_size_bytes"],
        sha256[:12],
    )
    return ckpt_path, meta_path


def load_checkpoint(
    metadata_path: str | Path,
    model: nn.Module,
    dl_models_root: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Verify SHA-256 and path confinement, then load state_dict with weights_only=True."""
    root = Path(dl_models_root)
    meta_path = Path(metadata_path)
    _ensure_within_root(meta_path, root)
    if not meta_path.is_file():
        raise FileNotFoundError(f"Checkpoint metadata not found: {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ckpt_path = meta_path.parent / meta["checkpoint_filename"]
    _ensure_within_root(ckpt_path, root)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    actual_sha = _sha256_file(ckpt_path)
    expected_sha = meta["checkpoint_sha256"]
    if actual_sha != expected_sha:
        raise ValueError(
            f"Checkpoint SHA-256 verification FAILED for {ckpt_path}: "
            f"expected {expected_sha}, got {actual_sha}"
        )

    state_dict = torch.load(ckpt_path, map_location=map_location, weights_only=True)
    model.load_state_dict(state_dict)
    return model, meta
