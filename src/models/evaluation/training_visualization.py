"""Diagnostic visualization helpers for Phase 4 deep learning experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_loss_curves(
    histories: dict[str, dict[str, list[float]]],
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(histories), figsize=(5 * len(histories), 4), squeeze=False)
    for ax, (label, hist) in zip(axes[0], histories.items()):
        epochs = range(1, len(hist["train_loss"]) + 1)
        ax.plot(epochs, hist["train_loss"], marker="o", label="Train loss")
        ax.plot(epochs, hist["val_loss"], marker="s", label="Val loss")
        ax.set_title(f"{label}: Loss Curve")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Masked Huber Loss")
        ax.legend()
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_dl_comparison_plot(
    rows: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    models = [r["model"] for r in rows]
    h15 = [r["mae_15m"] for r in rows]
    h30 = [r["mae_30m"] for r in rows]
    h60 = [r["mae_60m"] for r in rows]

    x = np.arange(len(models))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(x - w, h15, w, label="15 min")
    ax.bar(x, h30, w, label="30 min")
    ax.bar(x + w, h60, w, label="60 min")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylabel("MAE (original speed units)")
    ax.set_title("Validation MAE Comparison: Deep Learning vs Phase 3 Reference")
    ax.legend()
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
