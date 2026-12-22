"""Unit and integration tests for Phase 8 Stage 2 (clean-checkout safe)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.analytics.forecast_verification import compute_forecast_verification
from src.forecasting.continuous_forecasting import CompatibilityRefusedError, ContinuousForecaster
from src.ingestion.validation import (
    bin_to_sampling_grid,
    check_compatibility_gate,
    convert_speed,
    local_naive_to_utc,
    redact_secrets_in_url,
    utc_to_local_naive,
    validate_observation_speed,
)
from src.storage.database import Database
from src.storage.repositories import TrafficRepository


def _make_repo(tmp_path: Path) -> TrafficRepository:
    return TrafficRepository(Database(tmp_path / "test.db"))


def test_secret_url_redaction() -> None:
    url = "https://api.example.com/flow?key=SECRET123&point=34.1,-118.2&token=XYZ"
    redacted = redact_secrets_in_url(url)
    assert "SECRET123" not in redacted
    assert "XYZ" not in redacted
    assert "key=REDACTED" in redacted
    assert "token=REDACTED" in redacted
    assert "point=34.1%2C-118.2" in redacted


def test_dst_conversion_across_2012_03_11_boundary() -> None:
    # Before US spring-forward in America/Los_Angeles: PST (UTC-8)
    utc_pre, _ = local_naive_to_utc("2012-03-11T01:55:00", "America/Los_Angeles")
    assert utc_pre == "2012-03-11T09:55:00Z"
    assert utc_to_local_naive(utc_pre, "America/Los_Angeles") == "2012-03-11T01:55:00"

    # After US spring-forward in America/Los_Angeles: PDT (UTC-7)
    utc_post, _ = local_naive_to_utc("2012-03-11T03:00:00", "America/Los_Angeles")
    assert utc_post == "2012-03-11T10:00:00Z"
    assert utc_to_local_naive(utc_post, "America/Los_Angeles") == "2012-03-11T03:00:00"


def test_exact_unit_conversions_and_grid_binning() -> None:
    assert convert_speed(60.0, "mph", "km/h") == pytest.approx(96.56064)
    assert convert_speed(96.56064, "km/h", "mph") == pytest.approx(60.0)
    assert convert_speed(None, "mph", "km/h") is None

    on_grid = datetime(2012, 5, 23, 15, 30, 45, tzinfo=timezone.utc)
    snapped = bin_to_sampling_grid(on_grid, interval_minutes=5, tolerance_seconds=60)
    assert snapped == datetime(2012, 5, 23, 15, 30, 0, tzinfo=timezone.utc)

    off_grid = datetime(2012, 5, 23, 15, 32, 30, tzinfo=timezone.utc)
    assert bin_to_sampling_grid(off_grid, interval_minutes=5, tolerance_seconds=60) is None


def test_validate_observation_speed_rules() -> None:
    assert validate_observation_speed(None) == (None, False, "missing")
    assert validate_observation_speed(0.0) == (None, False, "missing_zero_or_negative")
    assert validate_observation_speed(-5.0) == (None, False, "missing_zero_or_negative")
    assert validate_observation_speed("bad") == (None, False, "invalid_non_numeric")
    assert validate_observation_speed(float("inf")) == (None, False, "invalid_non_finite")
    assert validate_observation_speed(62.5) == (62.5, True, "ok")
    assert validate_observation_speed(150.0, max_plausible=120.0) == (150.0, True, "implausible_range")


def test_compatibility_gate_refuses_incompatible_source() -> None:
    pune_meta = {
        "semantics": "probe_segment_speed",
        "sampling_interval_minutes": 1,
        "native_unit": "km/h",
        "normalized_unit": "km/h",
        "geography": "pune_india",
    }
    res = check_compatibility_gate(
        pune_meta, valid_training_sensors={"773869"}, source_sensors={"PUNE_01"}
    )
    assert not res.compatible
    assert "model not validated for this source" in res.reason
    assert res.checks["semantics_and_interval"] is False
    assert res.checks["sensor_mapping_verified"] is False
    assert res.checks["geography_matches"] is False


def test_mode_isolation_sql_injection_and_retention_purge(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    repo.upsert_observations(
        [
            {
                "mode": "replay",
                "source": "metr-la-val-replay",
                "segment_id": "773869",
                "timestamp_utc": "2012-05-23T22:00:00Z",
                "local_timestamp": "2012-05-23T15:00:00",
                "source_timezone": "America/Los_Angeles",
                "speed": 60.0,
                "observed": True,
                "native_unit": "speed_units_unverified",
                "normalized_unit": "speed_units_unverified",
                "quality_status": "ok",
            },
            {
                "mode": "live",
                "source": "metr-la-val-replay",
                "segment_id": "773869",
                "timestamp_utc": "2012-05-23T22:00:00Z",
                "local_timestamp": "2012-05-23T15:00:00",
                "source_timezone": "America/Los_Angeles",
                "speed": 25.0,
                "observed": True,
                "native_unit": "speed_units_unverified",
                "normalized_unit": "speed_units_unverified",
                "quality_status": "ok",
            },
        ]
    )
    # Replay and live never mix.
    replay_rows = repo.get_history("replay", "metr-la-val-replay")
    live_rows = repo.get_history("live", "metr-la-val-replay")
    assert len(replay_rows) == 1 and replay_rows[0]["speed"] == 60.0
    assert len(live_rows) == 1 and live_rows[0]["speed"] == 25.0

    # SQL injection attempt is harmless due to parameterized queries.
    inj = repo.get_history("replay", "metr-la-val-replay", sensor_id="773869' OR '1'='1")
    assert inj == []

    # Idempotent upsert keeps row count = 1.
    repo.upsert_observations(replay_rows)
    assert len(repo.get_history("replay", "metr-la-val-replay")) == 1

    # Retention purge deletes older rows only.
    purged = repo.purge_older_than("replay", "metr-la-val-replay", "2012-05-24T00:00:00Z")
    assert purged["observations"] == 1
    assert len(repo.get_history("live", "metr-la-val-replay")) == 1


def test_worker_lease_prevents_overlap(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    assert repo.acquire_lease("job1", "worker-a", ttl_seconds=60) is True
    assert repo.acquire_lease("job1", "worker-b", ttl_seconds=60) is False
    repo.release_lease("job1", "worker-a")
    assert repo.acquire_lease("job1", "worker-b", ttl_seconds=60) is True


def test_forecast_verification_joins_observed_targets_only(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    repo.insert_forecasts(
        [
            {
                "mode": "replay",
                "source": "s1",
                "sensor_id": "773869",
                "as_of_utc": "2012-05-23T22:00:00Z",
                "forecast_timestamp_utc": "2012-05-23T22:15:00Z",
                "source_timezone": "America/Los_Angeles",
                "horizon_minutes": 15,
                "predicted_speed": 60.0,
                "unit": "speed_units_unverified",
                "congestion_category": "low",
                "congestion_basis": "dataset-relative",
                "threshold_version": "v1",
                "model_name": "xgboost_p5",
                "model_version": "phase5-opt-v1",
                "artifact_sha256": "abc",
                "imputed_fraction": 0.0,
            },
            {
                "mode": "replay",
                "source": "s1",
                "sensor_id": "773869",
                "as_of_utc": "2012-05-23T22:00:00Z",
                "forecast_timestamp_utc": "2012-05-23T22:30:00Z",
                "source_timezone": "America/Los_Angeles",
                "horizon_minutes": 30,
                "predicted_speed": 55.0,
                "unit": "speed_units_unverified",
                "congestion_category": "moderate",
                "congestion_basis": "dataset-relative",
                "threshold_version": "v1",
                "model_name": "xgboost_p5",
                "model_version": "phase5-opt-v1",
                "artifact_sha256": "abc",
                "imputed_fraction": 0.0,
            },
        ]
    )
    repo.upsert_observations(
        [
            # Observed target for +15m
            {
                "mode": "replay",
                "source": "s1",
                "segment_id": "773869",
                "timestamp_utc": "2012-05-23T22:15:00Z",
                "local_timestamp": "2012-05-23T15:15:00",
                "source_timezone": "America/Los_Angeles",
                "speed": 63.0,
                "observed": True,
                "native_unit": "speed_units_unverified",
                "normalized_unit": "speed_units_unverified",
                "quality_status": "ok",
            },
            # Missing target for +30m (must be excluded)
            {
                "mode": "replay",
                "source": "s1",
                "segment_id": "773869",
                "timestamp_utc": "2012-05-23T22:30:00Z",
                "local_timestamp": "2012-05-23T15:30:00",
                "source_timezone": "America/Los_Angeles",
                "speed": None,
                "observed": False,
                "native_unit": "speed_units_unverified",
                "normalized_unit": "speed_units_unverified",
                "quality_status": "missing",
            },
        ]
    )
    ver = compute_forecast_verification(repo, "replay", "s1")
    assert ver["total_verified_pairs"] == 1
    assert ver["by_horizon"][0]["horizon_minutes"] == 15
    assert ver["by_horizon"][0]["mae"] == pytest.approx(3.0)
    assert ver["by_horizon"][0]["mean_bias"] == pytest.approx(-3.0)


def test_continuous_forecaster_refuses_incompatible_source(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    repo.upsert_data_source(
        {
            "source_name": "pune-obs-only",
            "mode": "live",
            "semantics": "probe_segment_speed",
            "geography": "pune_india",
            "sampling_interval_minutes": 1,
            "source_timezone": "Asia/Kolkata",
            "native_unit": "km/h",
            "normalized_unit": "km/h",
            "compatibility_status": "observations_only",
            "compatibility_reason": "model not validated for this source",
            "license_status": "unclear",
            "retention_days": 30,
        }
    )

    class _DummyEngine:
        sampling_min = 5
        valid_sensors = {"773869"}
        manifest = {"models": {}}

    ing_cfg = {
        "mode": {"forecast_enabled_for_sources": ["metr-la-val-replay"]},
        "forecasting": {"window_length": 13, "horizons_minutes": [15, 30, 60]},
        "ingestion": {"freshness_threshold_minutes": 15},
    }
    fc = ContinuousForecaster(repo, _DummyEngine(), ing_cfg)  # type: ignore[arg-type]
    with pytest.raises(CompatibilityRefusedError, match="model not validated"):
        fc.forecast_for_timestamp(
            mode="live",
            source="pune-obs-only",
            as_of_utc="2026-12-22T12:00:00Z",
            sensor_ids=["PUNE_01"],
            source_timezone="Asia/Kolkata",
            unit="km/h",
        )


def test_replay_provider_uses_val_split_only() -> None:
    val_targets = Path("data/processed/metr-la/targets_raw_val.npy")
    if not val_targets.exists():
        pytest.skip("Real METR-LA processed data not present.")
    from src.ingestion.providers.replay_provider import MetrLaReplayProvider

    prov = MetrLaReplayProvider()
    assert prov._split_name == "val"
    assert prov.total_steps == 5141
    assert prov.coords_by_id and len(prov.coords_by_id) == 207
