"""Tests for Model B: TrafficGRU."""

import torch

from src.models.deep_learning.gru_model import TrafficGRU


def test_gru_forward_shape():
    x = torch.randn(3, 12, 7, 6)
    m = TrafficGRU(input_size=6, n_sensors=7, horizon_steps=12, hidden_size=16, num_layers=2, dropout=0.1)
    y = m(x)
    assert y.shape == (3, 12, 7)
    assert torch.isfinite(y).all()
