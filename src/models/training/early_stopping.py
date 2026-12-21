"""Early stopping driven strictly by validation loss."""

from __future__ import annotations

import copy
from typing import Any

import torch.nn as nn


class EarlyStopping:
    """Stops training when validation loss fails to improve and stores best state_dict."""

    def __init__(self, patience: int = 4, min_delta: float = 0.0) -> None:
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_loss: float = float("inf")
        self.best_epoch: int = -1
        self.counter: int = 0
        self.should_stop: bool = False
        self.best_state_dict: dict[str, Any] | None = None

    def step(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = float(val_loss)
            self.best_epoch = int(epoch)
            self.counter = 0
            self.best_state_dict = copy.deepcopy(
                {k: v.detach().cpu() for k, v in model.state_dict().items()}
            )
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False

    def restore_best(self, model: nn.Module) -> None:
        if self.best_state_dict is not None:
            model.load_state_dict(self.best_state_dict)
