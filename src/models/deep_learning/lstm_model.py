"""Model A: Shared-weight LSTM across sensors with optional learned sensor embedding."""

from __future__ import annotations

import torch
import torch.nn as nn


class TrafficLSTM(nn.Module):
    """Shared-weight LSTM treating sensors as an extra batch dimension.

    Input:  (batch, input_steps, n_sensors, input_size)
    Output: (batch, horizon_steps, n_sensors)
    """

    def __init__(
        self,
        input_size: int,
        n_sensors: int,
        horizon_steps: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.0,
        use_sensor_embedding: bool = False,
        embedding_dim: int = 8,
    ) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.n_sensors = int(n_sensors)
        self.horizon_steps = int(horizon_steps)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.use_sensor_embedding = bool(use_sensor_embedding)

        effective_in = self.input_size
        if self.use_sensor_embedding:
            self.sensor_emb = nn.Embedding(self.n_sensors, int(embedding_dim))
            effective_in += int(embedding_dim)
        else:
            self.sensor_emb = None

        lstm_dropout = float(dropout) if self.num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=effective_in,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.head = nn.Linear(self.hidden_size, self.horizon_steps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input (B, T, N, F), got {tuple(x.shape)}")
        B, T, N, F = x.shape
        if self.sensor_emb is not None:
            ids = torch.arange(N, device=x.device)
            emb = self.sensor_emb(ids).view(1, 1, N, -1).expand(B, T, N, -1)
            x = torch.cat([x, emb], dim=-1)

        # Reshape to (B * N, T, F_eff) for shared-weight temporal modeling.
        seq = x.permute(0, 2, 1, 3).reshape(B * N, T, -1)
        out, _ = self.lstm(seq)
        last_hidden = out[:, -1, :]  # (B * N, H)
        pred = self.head(last_hidden)  # (B * N, horizon_steps)
        return pred.view(B, N, self.horizon_steps).permute(0, 2, 1).contiguous()
