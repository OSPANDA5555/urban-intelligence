"""Model C: Spatial-Temporal Graph Convolution + Shared-Weight GRU."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class GraphTemporalGRU(nn.Module):
    """Fixed-buffer dense graph convolution at each timestep followed by a GRU.

    Compares directly against `TrafficGRU` (no-graph ablation) to quantify the
    value of the road-network adjacency matrix.

    Input:  (batch, input_steps, n_sensors, input_size)
    Output: (batch, horizon_steps, n_sensors)
    """

    def __init__(
        self,
        adj_normalized: np.ndarray,
        input_size: int,
        horizon_steps: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        adj_arr = np.asarray(adj_normalized, dtype=np.float32)
        if adj_arr.ndim != 2 or adj_arr.shape[0] != adj_arr.shape[1]:
            raise ValueError(f"adj_normalized must be square 2D, got {adj_arr.shape}")

        self.n_sensors = int(adj_arr.shape[0])
        self.input_size = int(input_size)
        self.horizon_steps = int(horizon_steps)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)

        # Fixed, non-trainable normalized adjacency buffer.
        self.register_buffer("adj", torch.from_numpy(adj_arr))

        # Concatenate self features + neighbor-aggregated features -> linear + ReLU.
        self.gcn_proj = nn.Linear(self.input_size * 2, self.hidden_size)
        self.act = nn.ReLU()

        gru_dropout = float(dropout) if self.num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=self.hidden_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )
        self.head = nn.Linear(self.hidden_size, self.horizon_steps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input (B, T, N, F), got {tuple(x.shape)}")
        B, T, N, F = x.shape
        if N != self.n_sensors:
            raise ValueError(f"Input sensor count {N} != graph size {self.n_sensors}")

        # Graph propagation at every timestep: (N, N) @ (B, T, N, F) -> (B, T, N, F)
        nbr = torch.einsum("ij,btjf->btif", self.adj, x)
        gcn_in = torch.cat([x, nbr], dim=-1)  # (B, T, N, 2*F)
        h_spatial = self.act(self.gcn_proj(gcn_in))  # (B, T, N, H)

        seq = h_spatial.permute(0, 2, 1, 3).reshape(B * N, T, self.hidden_size)
        out, _ = self.gru(seq)
        pred = self.head(out[:, -1, :])
        return pred.view(B, N, self.horizon_steps).permute(0, 2, 1).contiguous()
