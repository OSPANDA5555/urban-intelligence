"""Tests for uniform prediction shapes across all three DL architectures."""

import numpy as np
import torch

from src.models.deep_learning.graph_temporal_model import GraphTemporalGRU
from src.models.deep_learning.gru_model import TrafficGRU
from src.models.deep_learning.lstm_model import TrafficLSTM


def test_all_dl_models_identical_output_shape():
    x = torch.randn(2, 12, 5, 6)
    adj = np.eye(5, dtype=np.float32)
    for model in [
        TrafficLSTM(6, 5, 12, hidden_size=8),
        TrafficGRU(6, 5, 12, hidden_size=8),
        GraphTemporalGRU(adj, 6, 12, hidden_size=8),
    ]:
        out = model(x)
        assert out.shape == (2, 12, 5)
