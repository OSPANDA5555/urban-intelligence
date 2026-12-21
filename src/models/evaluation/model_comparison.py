"""Model comparison table and diagnostic visualization helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def build_comparison_table(
    records: list[dict[str, Any]],
) -> pd.DataFrame:
    """Convert flat metric records into a sorted DataFrame by horizon and MAE."""
    df = pd.DataFrame(records)
    if df.empty:
        return df
    return df.sort_values(["horizon_minutes", "mae"], ascending=[True, True]).reset_index(
        drop=True
    )


def save_validation_plots(
    comparison_df: pd.DataFrame,
    best_preds_by_horizon: dict[int, tuple[np.ndarray, np.ndarray]],
    perm_importance_by_horizon: dict[int, dict[str, Any]],
    output_dir: Path,
) -> list[Path]:
    """Generate and save Phase 3 diagnostic plots under reports/phase_3/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Model MAE comparison across horizons.
    fig, ax = plt.subplots(figsize=(10, 5))
    pivot = comparison_df.pivot(index="model", columns="horizon_minutes", values="mae")
    pivot.plot(kind="bar", ax=ax)
    ax.set_title("Validation MAE by Model and Forecast Horizon (METR-LA)")
    ax.set_ylabel("MAE (raw speed units)")
    ax.set_xlabel("Model")
    ax.legend(title="Horizon (min)")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    p1 = output_dir / "val_mae_comparison.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Actual vs predicted & residual distribution for 15-min best model.
    if 15 in best_preds_by_horizon:
        yt, yp = best_preds_by_horizon[15]
        rng = np.random.default_rng(42)
        sample_idx = rng.choice(len(yt), size=min(5000, len(yt)), replace=False)
        err = yp - yt

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        axes[0].scatter(yt[sample_idx], yp[sample_idx], alpha=0.2, s=8)
        lo, hi = float(min(yt[sample_idx].min(), yp[sample_idx].min())), float(max(yt[sample_idx].max(), yp[sample_idx].max()))
        axes[0].plot([lo, hi], [lo, hi], "r--", linewidth=1.5)
        axes[0].set_title("Actual vs Predicted (15-min Best Val Model)")
        axes[0].set_xlabel("Actual speed")
        axes[0].set_ylabel("Predicted speed")

        axes[1].hist(err, bins=60, edgecolor="black", alpha=0.8)
        axes[1].axvline(0.0, color="red", linestyle="--")
        axes[1].set_title("Validation Residual Distribution (pred - actual, 15-min)")
        axes[1].set_xlabel("Error (raw speed units)")
        axes[1].set_ylabel("Count")
        plt.tight_layout()
        p2 = output_dir / "val_actual_vs_pred_residuals_15m.png"
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        saved.append(p2)

    # 3. Grouped permutation importance (validation subsample).
    if perm_importance_by_horizon:
        fig, axes = plt.subplots(1, len(perm_importance_by_horizon), figsize=(5 * len(perm_importance_by_horizon), 4), squeeze=False)
        for ax, (h, info) in zip(axes[0], sorted(perm_importance_by_horizon.items())):
            groups = info["groups"]
            names = list(groups.keys())
            vals = [groups[g]["mae_increase_mean"] for g in names]
            errs = [groups[g]["mae_increase_std"] for g in names]
            ax.barh(names, vals, xerr=errs, alpha=0.85)
            ax.set_title(f"Grouped Perm. Imp. ({h}-min)")
            ax.set_xlabel("MAE increase")
        plt.tight_layout()
        p3 = output_dir / "val_grouped_permutation_importance.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        saved.append(p3)

    return saved
