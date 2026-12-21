"""Append-only CSV experiment tracker for Phase 4 deep learning runs."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

FIELDNAMES = [
    "experiment_id",
    "model",
    "split",
    "dataset_fingerprint",
    "input_steps",
    "horizon_steps",
    "hyperparameters",
    "seed",
    "device",
    "status",
    "reason",
    "train_seconds",
    "epochs_run",
    "best_epoch",
    "best_val_loss",
    "param_count",
    "predict_ms",
    "mae_15m",
    "rmse_15m",
    "r2_15m",
    "mae_30m",
    "rmse_30m",
    "r2_30m",
    "mae_60m",
    "rmse_60m",
    "r2_60m",
]


def append_dl_experiment(log_path: str | Path, row: dict[str, Any]) -> None:
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in FIELDNAMES})
