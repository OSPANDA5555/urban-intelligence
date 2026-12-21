"""Tests for Model A: TrafficLSTM."""

import torch

from src.models.deep_learning.lstm_model import TrafficLSTM


def test_lstm_forward_shape_and_embedding():
    x = torch.randn(2, 12, 5, 6)
    m1 = TrafficLSTM(input_size=6, n_sensors=5, horizon_steps=12, hidden_size=16, num_layers=1)
    assert m1(x).shape == (2, 12, 5)

    m2 = TrafficLSTM(input_size=6, n_sensors=5, horizon_steps=12, hidden_size=16, num_layers=2, dropout=0.1, use_sensor_embedding=True, embedding_dim=4)
    assert m2(x).shape == (2, 12, 5)
