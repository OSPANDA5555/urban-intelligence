"""Tests for optimization structure: tuning code cannot accept test split."""

import inspect

from src.models.optimization.run_phase5_ml import run_phase5_ml


def test_optimization_signature_and_no_test_split_access():
    src = inspect.getsource(run_phase5_ml)
    assert 'splits"]["test"]' not in src
    assert "targets_raw_test" not in src
