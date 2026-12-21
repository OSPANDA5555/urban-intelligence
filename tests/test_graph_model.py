"""Tests for Model C: GraphTemporalGRU."""

import numpy as np
import pytest
import torch

from src.models.deep_learning.graph_temporal_model import GraphTemporalGRU


def test_graph_gru_forward_shape_and_fixed_buffer():
    adj = np.eye(5, dtype=np.float32)
    m = GraphTemporalGRU(adj_normalized=adj, input_size=6, horizon_steps=12, hidden_size=16, num_layers=1)
    x = torch.randn(2, 12, 5, 6)
    y = m(x)
    assert y.shape == (2, 12, 5)
    assert "adj" in dict(m.named_buffers())
    assert "adj" not in dict(m.named_parameters())


def test_graph_gru_rejects_sensor_mismatch():
    adj = np.eye(5, dtype=np.float32)
    m = GraphTemporalGRU(adj_normalized=adj, input_size=6, horizon_steps=12, hidden_size=8)
    with pytest.raises(ValueError, match="graph size"):
        m(torch.randn(2, 12, 4, 6))
