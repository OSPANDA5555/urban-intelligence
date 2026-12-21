"""Tests for PyTorch state_dict checkpoint saving, SHA-256 verification, and tamper detection."""

from pathlib import Path

import pytest
import torch

from src.models.deep_learning.gru_model import TrafficGRU
from src.models.training.checkpoint_manager import load_checkpoint, save_checkpoint


def test_checkpoint_roundtrip_and_tamper_detection(tmp_path: Path):
    torch.manual_seed(0)
    m = TrafficGRU(input_size=6, n_sensors=3, horizon_steps=4, hidden_size=8)
    x = torch.randn(2, 5, 3, 6)
    m.eval()
    with torch.no_grad():
        pred_before = m(x)

    ckpt_path, meta_path = save_checkpoint("gru", "test_run", m, tmp_path, {"seed": 0})
    m2 = TrafficGRU(input_size=6, n_sensors=3, horizon_steps=4, hidden_size=8)
    load_checkpoint(meta_path, m2, tmp_path)
    m2.eval()
    with torch.no_grad():
        pred_after = m2(x)
    assert torch.allclose(pred_before, pred_after)

    # Tamper with checkpoint bytes -> must fail SHA-256 verification.
    ckpt_path.write_bytes(ckpt_path.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="SHA-256 verification FAILED"):
        load_checkpoint(meta_path, m2, tmp_path)
