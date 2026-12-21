"""Tests for programmatic model card generation."""

from pathlib import Path

from src.models.evaluation.model_cards import generate_model_card_markdown


def test_model_card_contains_exact_numbers_from_results(tmp_path: Path):
    val_m = {"15": {"mae": 2.9412, "rmse": 5.3811, "r2": 0.8425, "mape_pct": 7.71}}
    test_m = {"15": {"mae": 3.0401, "rmse": 5.5312, "r2": 0.8291, "mape_pct": 7.95, "n_evaluated": 928845}}
    out = generate_model_card_markdown(
        model_name="xgboost_p5",
        architecture="XGBoost",
        dataset_name="METR-LA",
        dataset_license_status="unclear",
        dataset_fingerprint="fp123",
        features_desc="23 causal features",
        horizons_desc="15/30/60 min",
        training_config={"max_depth": 8},
        artifact_sha256="sha123",
        val_metrics=val_m,
        test_metrics=test_m,
        benchmark_row={"device": "cpu", "full_network_median_ms": 12.3, "full_network_p95_ms": 15.6, "model_size_mb": 6.1, "peak_rss_mb": 200.0},
        output_path=tmp_path / "card.md",
    )
    txt = out.read_text(encoding="utf-8")
    assert "2.9412" in txt and "3.0401" in txt and "unclear" in txt and "Test-Set Reuse" in txt
