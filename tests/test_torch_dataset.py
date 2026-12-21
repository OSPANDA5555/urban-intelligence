"""Tests for TrafficTorchDataset NaN sanitization and window bounds."""

import numpy as np
import pandas as pd
import torch

from src.data.torch_dataset import TrafficTorchDataset
from src.features.sequence_generator import TrafficWindowDataset


def test_torch_dataset_no_nan_inputs_and_shapes():
    n_time, n_sensors, n_feat = 30, 4, 6
    feat = np.ones((n_time, n_sensors, n_feat), dtype=np.float32)
    feat[5, 2, 0] = np.nan
    feat[6, 1, 0] = np.inf
    obs = np.ones((n_time, n_sensors), dtype=bool)
    obs[20, 0] = False
    tgt = np.where(obs, 50.0, np.nan).astype(np.float32)
    ts = pd.date_range("2020-01-01", periods=n_time, freq="5min").to_numpy()

    win = TrafficWindowDataset(feat, tgt, obs, ts, ["a", "b", "c", "d"], input_steps=12, horizon_steps=12)
    ds = TrafficTorchDataset(win, scaler_mean=50.0, scaler_std=10.0, nan_fill_value=0.0)
    x, y, m = ds[0]

    assert x.shape == (12, 4, 6)
    assert y.shape == (12, 4)
    assert m.shape == (12, 4)
    assert x.dtype == torch.float32
    assert torch.isfinite(x).all()
    assert torch.isfinite(y).all()
    assert float(m[8, 0].item()) == 0.0  # t=12+8=20 missing target
