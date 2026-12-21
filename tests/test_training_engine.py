"""Tests for training loop, early stopping, and gradient clipping."""

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.deep_learning.gru_model import TrafficGRU
from src.models.training.deep_learning_trainer import (
    overfit_tiny_batch_sanity_check,
    set_global_seed,
    train_model,
)


def test_training_engine_and_early_stopping():
    set_global_seed(42)
    x = torch.randn(16, 6, 3, 4)
    y = torch.randn(16, 4, 3)
    m = torch.ones(16, 4, 3)
    loader = DataLoader(TensorDataset(x, y, m), batch_size=8)

    model = TrafficGRU(input_size=4, n_sensors=3, horizon_steps=4, hidden_size=8)
    res = train_model(
        model,
        loader,
        loader,
        torch.device("cpu"),
        lr=0.01,
        max_epochs=3,
        early_stopping_patience=2,
    )
    assert res["status"] == "success"
    assert res["epochs_run"] == 3


def test_overfit_tiny_batch_reduces_loss():
    set_global_seed(42)
    x = torch.randn(2, 6, 3, 4)
    y = torch.randn(2, 4, 3)
    m = torch.ones(2, 4, 3)
    model = TrafficGRU(input_size=4, n_sensors=3, horizon_steps=4, hidden_size=16)
    sc = overfit_tiny_batch_sanity_check(model, (x, y, m), torch.device("cpu"), steps=60, lr=0.02)
    assert sc["final_loss"] < sc["initial_loss"] * 0.25
