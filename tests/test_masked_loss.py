"""Tests for masked loss zero-gradient guarantee."""

import torch

from src.models.evaluation.deep_learning_metrics import masked_huber_loss, masked_mse_loss


def test_masked_targets_contribute_zero_loss_and_zero_gradient():
    preds = torch.tensor([[1.0, 100.0]], requires_grad=True)
    targets = torch.tensor([[1.0, -999.0]])
    mask = torch.tensor([[1.0, 0.0]])

    loss_mse = masked_mse_loss(preds, targets, mask)
    assert float(loss_mse.item()) == 0.0
    loss_mse.backward()
    assert float(preds.grad[0, 1].item()) == 0.0

    preds2 = torch.tensor([[2.0, 100.0]], requires_grad=True)
    loss_hub = masked_huber_loss(preds2, targets, mask, delta=1.0)
    loss_hub.backward()
    assert float(preds2.grad[0, 1].item()) == 0.0
