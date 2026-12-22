"""Tests for PredictionEngine validation, missing handling, and fail-closed loading."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.serving.prediction_engine import PredictionEngine, PredictionInputError

_HAS_PROD = Path("models/phase5/xgboost/xgboost_h15m.json").is_file()


def _sample_window(n: int = 13, start: str = "2012-05-23T08:00:00"):
    ts = [t.isoformat() for t in pd.date_range(start, periods=n, freq="5min")]
    speeds = [60.0 + (i % 3) for i in range(n)]
    return ts, speeds


@pytest.mark.skipif(not _HAS_PROD, reason="Phase 5 production artifacts not present")
def test_engine_predicts_single_and_multiple_and_matches():
    engine = PredictionEngine()
    assert engine.all_models_ready()
    ts, speeds = _sample_window(13)
    sid = engine.sensor_ids[0]

    single = engine.predict_single(sid, ts, speeds, 15)
    multi = engine.predict_multiple(sid, ts, speeds)
    assert single["predicted_speed"] == multi["forecasts"][0]["predicted_speed"]
    assert single["model_name"] == "xgboost_p5"
    assert "prediction_interval" in single
    assert single["congestion"]["basis"] == "dataset-relative, not an official traffic standard"


@pytest.mark.skipif(not _HAS_PROD, reason="Phase 5 production artifacts not present")
def test_engine_rejects_bad_inputs():
    engine = PredictionEngine()
    sid = engine.sensor_ids[0]
    ts, speeds = _sample_window(13)

    with pytest.raises(PredictionInputError, match="Unknown sensor_id"):
        engine.predict_single("INVALID_999", ts, speeds, 15)

    with pytest.raises(PredictionInputError, match="Expected exactly 13"):
        engine.predict_single(sid, ts[:-1], speeds[:-1], 15)

    bad_zero = list(speeds)
    bad_zero[3] = 0.0
    with pytest.raises(PredictionInputError, match="send null"):
        engine.predict_single(sid, ts, bad_zero, 15)

    bad_neg = list(speeds)
    bad_neg[2] = -5.0
    with pytest.raises(PredictionInputError, match="send null"):
        engine.predict_single(sid, ts, bad_neg, 15)

    bad_ts = list(ts)
    bad_ts[5] = bad_ts[4]
    with pytest.raises(PredictionInputError, match="strictly increasing"):
        engine.predict_single(sid, bad_ts, speeds, 15)

    too_many_nulls = [None] * 10 + [60.0] * 3
    with pytest.raises(PredictionInputError, match="Missing fraction"):
        engine.predict_single(sid, ts, too_many_nulls, 15)

    with pytest.raises(PredictionInputError, match="Unsupported horizon"):
        engine.predict_single(sid, ts, speeds, 45)


@pytest.mark.skipif(not _HAS_PROD, reason="Phase 5 production artifacts not present")
def test_engine_handles_null_missing_with_warning():
    engine = PredictionEngine()
    sid = engine.sensor_ids[0]
    ts, speeds = _sample_window(13)
    speeds[4] = None
    speeds[5] = None
    res = engine.predict_single(sid, ts, speeds, 15)
    assert res["imputed_fraction"] > 0.0
    assert len(res["warnings"]) >= 1


@pytest.mark.skipif(not _HAS_PROD, reason="Phase 5 production artifacts not present")
def test_engine_fails_closed_on_tampered_manifest_hash(tmp_path: Path):
    manifest = json.loads(Path("configs/production_manifest.json").read_text())
    manifest["models"]["15"]["artifact_sha256"] = "0" * 64
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text(json.dumps(manifest), encoding="utf-8")

    engine = PredictionEngine(manifest_path_override=bad_manifest)
    assert not engine.all_models_ready()
    assert 15 not in engine.available_horizons()
    assert engine.get_health_info()["models"]["15"]["status"] == "unavailable"
