"""Tests for the one-shot Phase 5 test gate."""

from pathlib import Path

import pytest

from src.models.evaluation.phase5_test_gate import (
    freeze_phase5_selection,
    verify_phase5_test_gate,
)


def test_phase5_gate_blocks_without_frozen_and_on_rerun(tmp_path: Path):
    fp = tmp_path / "frozen_selection.json"
    rp = tmp_path / "test_results.json"

    with pytest.raises(FileNotFoundError, match="not found"):
        verify_phase5_test_gate(fp, rp)

    freeze_phase5_selection({"winner": "xgboost_p5"}, "fp123", fp)
    loaded = verify_phase5_test_gate(fp, rp)
    assert loaded["selection"]["winner"] == "xgboost_p5"

    rp.write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="strictly one-shot"):
        verify_phase5_test_gate(fp, rp)
