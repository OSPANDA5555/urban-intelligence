"""Tests for RestrictedAdjacencyUnpickler, .npz caching, and ID alignment."""

import pickle
from pathlib import Path

import numpy as np
import pytest

from src.data.graph_loader import (
    load_adjacency_npz,
    normalize_adjacency,
    safe_load_adjacency_pickle_once,
    validate_adjacency,
)


def test_restricted_unpickler_rejects_disallowed_global(tmp_path: Path):
    class Evil:
        def __reduce__(self):
            import os
            return (os.system, ("echo should_never_run",))

    pkl_path = tmp_path / "evil.pkl"
    pkl_path.write_bytes(pickle.dumps(Evil(), protocol=0))
    with pytest.raises(pickle.UnpicklingError, match="Blocked disallowed pickle global"):
        safe_load_adjacency_pickle_once(pkl_path, tmp_path / "out.npz")


def test_valid_adjacency_roundtrips_to_npz_and_validates(tmp_path: Path):
    ids = ["s0", "s1", "s2"]
    adj = np.array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.2], [0.0, 0.2, 1.0]], dtype=np.float32)
    pkl_path = tmp_path / "adj.pkl"
    pkl_path.write_bytes(pickle.dumps([ids, {s: i for i, s in enumerate(ids)}, adj], protocol=4))
    npz_path = tmp_path / "adj.npz"

    loaded = safe_load_adjacency_pickle_once(pkl_path, npz_path)
    assert npz_path.is_file()
    reloaded = load_adjacency_npz(npz_path)
    assert reloaded["sensor_ids"] == ids
    assert np.allclose(reloaded["adj_mx"], adj)

    report = validate_adjacency(reloaded["adj_mx"], reloaded["sensor_ids"], ids)
    assert report["valid"] is True

    rw = normalize_adjacency(adj, method="random_walk", add_self_loops=True)
    assert np.allclose(rw.sum(axis=1), 1.0)


def test_adjacency_mismatched_sensor_order_fails():
    adj = np.eye(3, dtype=np.float32)
    with pytest.raises(ValueError, match="do NOT match"):
        validate_adjacency(adj, ["s0", "s2", "s1"], ["s0", "s1", "s2"])
