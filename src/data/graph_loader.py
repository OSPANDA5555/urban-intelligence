"""Safe sensor-graph adjacency loading (restricted unpickler -> .npz cache)."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Strictly allow ONLY the 3 NumPy array reconstruction globals observed in adj_mx.pkl.
ALLOWED_PICKLE_GLOBALS: frozenset[tuple[str, str]] = frozenset(
    {
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
    }
)


class RestrictedAdjacencyUnpickler(pickle.Unpickler):
    """Unpickler that rejects every global outside ALLOWED_PICKLE_GLOBALS."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in ALLOWED_PICKLE_GLOBALS:
            raise pickle.UnpicklingError(
                f"Blocked disallowed pickle global: {module}.{name}"
            )
        return super().find_class(module, name)


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def safe_load_adjacency_pickle_once(
    pkl_path: str | Path,
    npz_path: str | Path,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Load adj_mx.pkl ONCE via RestrictedAdjacencyUnpickler and save to .npz.

    If `npz_path` already exists, loads strictly from `.npz` with
    `allow_pickle=False` and never touches the pickle file again.
    """
    pkl = Path(pkl_path)
    npz = Path(npz_path)

    if npz.is_file():
        return load_adjacency_npz(npz)

    if not pkl.is_file():
        raise FileNotFoundError(f"Adjacency pickle not found: {pkl}")

    actual_sha = compute_sha256(pkl)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {pkl}: expected {expected_sha256}, got {actual_sha}"
        )

    raw_bytes = pkl.read_bytes()
    obj = RestrictedAdjacencyUnpickler(io.BytesIO(raw_bytes), encoding="latin1").load()

    if not isinstance(obj, (list, tuple)) or len(obj) != 3:
        raise ValueError(
            f"Unexpected adjacency pickle payload structure: {type(obj)} len={len(obj) if hasattr(obj, '__len__') else 'N/A'}"
        )

    sensor_ids_raw, _id_to_idx, adj_mx = obj
    sensor_ids = np.asarray([str(s) for s in sensor_ids_raw], dtype="U32")
    adj_arr = np.asarray(adj_mx, dtype=np.float32)

    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz, sensor_ids=sensor_ids, adj_mx=adj_arr)
    npz_sha = compute_sha256(npz)
    meta_path = npz.with_suffix(".meta.json")
    meta = {
        "source_pkl": pkl.name,
        "source_pkl_sha256": actual_sha,
        "npz_filename": npz.name,
        "npz_sha256": npz_sha,
        "n_sensors": int(len(sensor_ids)),
        "adj_shape": list(adj_arr.shape),
        "allowed_globals": [f"{m}.{n}" for m, n in sorted(ALLOWED_PICKLE_GLOBALS)],
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("Converted %s -> %s (sha256=%s...)", pkl.name, npz.name, npz_sha[:12])
    return {"sensor_ids": sensor_ids.tolist(), "adj_mx": adj_arr, "npz_sha256": npz_sha}


def load_adjacency_npz(npz_path: str | Path) -> dict[str, Any]:
    """Load cached adjacency strictly from .npz with allow_pickle=False."""
    npz = Path(npz_path)
    if not npz.is_file():
        raise FileNotFoundError(f"Cached adjacency .npz not found: {npz}")
    with np.load(npz, allow_pickle=False) as data:
        sensor_ids = [str(s) for s in data["sensor_ids"].tolist()]
        adj_mx = np.asarray(data["adj_mx"], dtype=np.float32)
    return {
        "sensor_ids": sensor_ids,
        "adj_mx": adj_mx,
        "npz_sha256": compute_sha256(npz),
    }


def validate_adjacency(
    adj_mx: np.ndarray,
    adj_sensor_ids: list[str],
    data_sensor_ids: list[str],
) -> dict[str, Any]:
    """Validate square shape, finite non-negative weights, and exact ID order match."""
    if adj_mx.ndim != 2 or adj_mx.shape[0] != adj_mx.shape[1]:
        raise ValueError(f"Adjacency matrix must be square 2D, got shape {adj_mx.shape}")
    if not np.all(np.isfinite(adj_mx)):
        raise ValueError("Adjacency matrix contains NaN or inf values.")
    if np.any(adj_mx < 0):
        raise ValueError("Adjacency matrix contains negative edge weights.")
    if len(adj_sensor_ids) != adj_mx.shape[0]:
        raise ValueError(
            f"Adjacency sensor_ids count ({len(adj_sensor_ids)}) != matrix size ({adj_mx.shape[0]})"
        )
    if adj_sensor_ids != data_sensor_ids:
        raise ValueError(
            "Adjacency sensor IDs do NOT match Phase 2 data sensor IDs in exact order. "
            "Refusing to silently reorder."
        )

    n = adj_mx.shape[0]
    nnz = int(np.count_nonzero(adj_mx))
    return {
        "valid": True,
        "shape": [n, n],
        "nonzero_entries": nnz,
        "density": round(nnz / (n * n), 6),
        "min_weight": float(adj_mx.min()),
        "max_weight": float(adj_mx.max()),
        "sensor_order_exact_match": True,
    }


def normalize_adjacency(
    adj_mx: np.ndarray,
    method: str = "random_walk",
    add_self_loops: bool = True,
) -> np.ndarray:
    """Normalize a non-negative dense adjacency matrix with optional self-loops."""
    A = np.asarray(adj_mx, dtype=np.float32).copy()
    if add_self_loops:
        np.fill_diagonal(A, np.maximum(np.diag(A), 1.0))

    deg = A.sum(axis=1)
    if method == "random_walk":
        inv_deg = np.where(deg > 1e-8, 1.0 / deg, 0.0).astype(np.float32)
        return (inv_deg[:, None] * A).astype(np.float32)
    if method == "symmetric":
        inv_sqrt_deg = np.where(deg > 1e-8, 1.0 / np.sqrt(deg), 0.0).astype(np.float32)
        return ((inv_sqrt_deg[:, None] * A) * inv_sqrt_deg[None, :]).astype(np.float32)
    raise ValueError(f"Unknown normalization method '{method}'. Use 'random_walk' or 'symmetric'.")
