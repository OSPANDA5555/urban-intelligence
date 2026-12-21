"""PyTorch Dataset wrapper over Phase 2 on-the-fly TrafficWindowDataset."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.features.sequence_generator import TrafficWindowDataset

logger = logging.getLogger(__name__)


def select_device() -> torch.device:
    """Select best available device: CUDA -> MPS (Apple) -> CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    logger.info("Selected PyTorch device: %s", device)
    return device


class TrafficTorchDataset(Dataset):
    """Wraps Phase 2 `TrafficWindowDataset` to return clean float32 tensors.

    Each item returns:
        inputs:      (input_steps, sensors, features) — NaN/inf replaced with `nan_fill_value`
        targets:     (horizon_steps, sensors)         — raw targets (NaN replaced with 0.0; masked!)
        target_mask: (horizon_steps, sensors)         — 1.0 where target is observed, else 0.0
    """

    def __init__(
        self,
        window_dataset: TrafficWindowDataset,
        scaler_mean: float,
        scaler_std: float,
        nan_fill_value: float = 0.0,
        stride: int = 1,
    ) -> None:
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        self.window_dataset = window_dataset
        self.scaler_mean = float(scaler_mean)
        self.scaler_std = float(scaler_std) if float(scaler_std) > 1e-8 else 1.0
        self.nan_fill_value = float(nan_fill_value)
        self.indices = np.arange(0, len(window_dataset), stride, dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_np, y_raw_np, y_mask_np, _ = self.window_dataset[int(self.indices[idx])]

        # Replace NaN/inf in inputs with constant (observed-mask channel marks missingness).
        x_clean = np.nan_to_num(
            x_np,
            nan=self.nan_fill_value,
            posinf=self.nan_fill_value,
            neginf=self.nan_fill_value,
        ).astype(np.float32, copy=False)

        # Target normalized in scaled space; missing entries zeroed out and masked off.
        obs_bool = np.asarray(y_mask_np, dtype=bool) & np.isfinite(y_raw_np)
        y_scaled = np.where(
            obs_bool,
            (np.asarray(y_raw_np, dtype=np.float32) - self.scaler_mean) / self.scaler_std,
            0.0,
        ).astype(np.float32, copy=False)
        mask_f32 = obs_bool.astype(np.float32, copy=False)

        return (
            torch.from_numpy(x_clean),
            torch.from_numpy(y_scaled),
            torch.from_numpy(mask_f32),
        )


def build_dataloader(
    dataset: TrafficTorchDataset,
    batch_size: int = 64,
    shuffle: bool = False,
    seed: int = 42,
    num_workers: int = 0,
) -> DataLoader:
    """Create a reproducible PyTorch DataLoader (`num_workers=0` safe on macOS)."""
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=shuffle,
        num_workers=int(num_workers),
        generator=gen if shuffle else None,
        drop_last=False,
    )
