"""Programmatic model card generator reading strictly from result files."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def generate_model_card_markdown(
    model_name: str,
    architecture: str,
    dataset_name: str,
    dataset_license_status: str,
    dataset_fingerprint: str,
    features_desc: str,
    horizons_desc: str,
    training_config: dict[str, Any],
    artifact_sha256: str,
    val_metrics: dict[str, Any],
    test_metrics: dict[str, Any] | None,
    benchmark_row: dict[str, Any] | None,
    output_path: str | Path,
) -> Path:
    """Generate a Markdown model card with zero hand-typed metrics."""
    lines = [
        f"# Model Card: {model_name}",
        "",
        "## Overview",
        f"- **Architecture:** {architecture}",
        f"- **Dataset:** {dataset_name} (Los Angeles highway loop detectors, Mar 1 – Jun 27, 2012)",
        f"- **Data License Status:** **{dataset_license_status}** (per Phase 1 research)",
        f"- **Dataset Fingerprint (SHA-256):** `{dataset_fingerprint}`",
        f"- **Artifact SHA-256:** `{artifact_sha256}`",
        "",
        "## Inputs, Targets & Horizons",
        f"- **Features:** {features_desc}",
        f"- **Horizons:** {horizons_desc}",
        "- **Config Reference:** `configs/phase5.yaml` & `configs/config.yaml`",
        f"- **Training Config:** `{training_config}`",
        "",
        "## Validation Performance (Original Speed Units, Masked Observed Targets)",
        "| Horizon | MAE | RMSE | R² | MAPE % (≥5) |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for h, m in sorted(val_metrics.items(), key=lambda kv: int(kv[0])):
        lines.append(
            f"| {h} min | {m['mae']} | {m['rmse']} | {m['r2']} | {m.get('mape_pct')} |"
        )

    lines.append("")
    lines.append("## Final Test Performance")
    lines.append(
        "> **Test-Set Reuse Disclosure:** The METR-LA test split was evaluated once in Phase 3 "
        "and once in Phase 4 for reporting only (never tuned on). Reported test metrics may be "
        "slightly optimistic."
    )
    if test_metrics is not None:
        lines.append("")
        lines.append("| Horizon | MAE | RMSE | R² | MAPE % (≥5) | Rows Eval |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
        for h, m in sorted(test_metrics.items(), key=lambda kv: int(kv[0])):
            lines.append(
                f"| {h} min | {m['mae']} | {m['rmse']} | {m['r2']} | {m.get('mape_pct')} | {m.get('n_evaluated')} |"
            )
    else:
        lines.append("_Pending one-shot test evaluation._")

    if benchmark_row is not None:
        lines.extend(
            [
                "",
                "## Performance Benchmark",
                f"- **Device:** `{benchmark_row.get('device')}`",
                f"- **Full-network median latency (ms):** `{benchmark_row.get('full_network_median_ms')}`",
                f"- **Full-network p95 latency (ms):** `{benchmark_row.get('full_network_p95_ms')}`",
                f"- **Model size (MB):** `{benchmark_row.get('model_size_mb')}`",
                f"- **Peak RSS (MB):** `{benchmark_row.get('peak_rss_mb')}`",
            ]
        )

    lines.extend(
        [
            "",
            "## Limitations & Intended Use",
            "- Validated **only** on METR-LA (207 Los Angeles highway sensors, Mar–Jun 2012).",
            "- **Not validated** for other cities, post-2012 traffic patterns, arterial streets, or live incidents.",
            "- High sensor outages (>30 min) remain `NaN` in input features; heavy congestion degrades short-term forecasts.",
            "",
        ]
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
