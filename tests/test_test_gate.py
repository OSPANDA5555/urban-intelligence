"""Tests for the one-shot Phase 3 test-set gate."""

from pathlib import Path

import pytest

from src.models.evaluation.test_gate import (
    check_test_gate_before_run,
    freeze_selected_configs,
)


def test_gate_refuses_without_frozen_config(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="frozen config file not found"):
        check_test_gate_before_run(tmp_path / "missing.json", tmp_path / "test_results.json")


def test_gate_refuses_tampered_frozen_config(tmp_path: Path):
    frozen_path = tmp_path / "frozen_configs.json"
    freeze_selected_configs({"15": {"winner": "xgboost"}}, "abc123", frozen_path)
    frozen_path.write_text(frozen_path.read_text(encoding="utf-8").replace("xgboost", "random_forest"), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        check_test_gate_before_run(frozen_path, tmp_path / "test_results.json")


def test_gate_refuses_second_test_run(tmp_path: Path):
    frozen_path = tmp_path / "frozen_configs.json"
    results_path = tmp_path / "test_results.json"
    freeze_selected_configs({"15": {"winner": "xgboost"}}, "abc123", frozen_path)
    results_path.write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="strictly one-shot"):
        check_test_gate_before_run(frozen_path, results_path)
