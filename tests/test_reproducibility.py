"""Tests for CPU reproducibility and consistent prediction shapes."""

import numpy as np
import torch

from src.models.deep_learning.lstm_model import TrafficLSTM
from src.models.training.deep_learning_trainer import set_global_seed


def test_cpu_reproducibility_same_seed():
    x = torch.randn(2, 8, 4, 6)
    set_global_seed(123)
    m1 = TrafficLSTM(6, 4, 6, hidden_size=8)
    y1 = m1(x).detach()

    set_global_seed(123)
    m2 = TrafficLSTM(6, 4, 6, hidden_size=8)
    y2 = m2(x).detach()

    assert torch.allclose(y1, y2)
