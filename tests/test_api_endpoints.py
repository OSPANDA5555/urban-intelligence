"""Tests for Phase 6 FastAPI endpoints, error handling, batch isolation, and security."""

from pathlib import Path

import pandas as pd
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from src.serving.api import create_app
from src.serving.prediction_engine import PredictionEngine

_HAS_PROD = Path("models/phase5/xgboost/xgboost_h15m.json").is_file()


def _sample_window(n: int = 13, start: str = "2012-05-23T08:00:00"):
    ts = [t.isoformat() for t in pd.date_range(start, periods=n, freq="5min")]
    speeds = [60.0 + (i % 3) for i in range(n)]
    return ts, speeds


@pytest.fixture(scope="module")
def client():
    if not _HAS_PROD:
        pytest.skip("Phase 5 production artifacts not present")
    engine = PredictionEngine()
    app = create_app(engine_override=engine)
    with TestClient(app) as tc:
        yield tc, engine


def test_health_ready_models_sensors(client):
    tc, engine = client
    r_h = tc.get("/health")
    assert r_h.status_code == 200
    assert r_h.json()["status"] == "ok"
    assert r_h.json()["available_horizons"] == [15, 30, 60]

    r_r = tc.get("/ready")
    assert r_r.status_code == 200
    assert r_r.json()["status"] == "ready"

    r_m = tc.get("/api/v1/models")
    assert r_m.status_code == 200
    body = r_m.text
    assert "/Users/" not in body  # Never expose filesystem paths
    assert len(r_m.json()["models"]) == 3
    assert len(r_m.json()["limitations"]) >= 1

    r_s = tc.get("/api/v1/sensors")
    assert r_s.status_code == 200
    assert r_s.json()["count"] == 207


def test_predict_single_multiple_and_batch_isolation(client):
    tc, engine = client
    sid = engine.sensor_ids[0]
    ts, speeds = _sample_window(13)

    r1 = tc.post("/api/v1/predict", json={"sensor_id": sid, "timestamps": ts, "speeds": speeds, "horizon_minutes": 15})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["model_name"] == "xgboost_p5"
    assert "request_id" in d1

    rm = tc.post("/api/v1/predict/multiple", json={"sensor_id": sid, "timestamps": ts, "speeds": speeds})
    assert rm.status_code == 200
    assert len(rm.json()["forecasts"]) == 3

    # Batch with 1 valid item and 1 invalid (zero speed) item -> HTTP 200, isolated error.
    bad_speeds = list(speeds)
    bad_speeds[0] = 0.0
    rb = tc.post(
        "/api/v1/predict/batch",
        json={
            "items": [
                {"sensor_id": sid, "timestamps": ts, "speeds": speeds, "horizon_minutes": 15},
                {"sensor_id": sid, "timestamps": ts, "speeds": bad_speeds, "horizon_minutes": 15},
            ]
        },
    )
    assert rb.status_code == 200
    res = rb.json()["results"]
    assert res[0]["status"] == "ok"
    assert res[0]["prediction"]["predicted_speed"] == d1["predicted_speed"]
    assert res[1]["status"] == "error"
    assert res[1]["code"] == "zero_or_negative_speed"

    # Oversized batch -> HTTP 413
    oversized = [{"sensor_id": sid, "timestamps": ts, "speeds": speeds, "horizon_minutes": 15}] * 65
    ro = tc.post("/api/v1/predict/batch", json={"items": oversized})
    assert ro.status_code == 413


def test_validation_replay_and_api_key_auth(client, monkeypatch):
    tc, engine = client
    sid = engine.sensor_ids[0]

    rr = tc.get(f"/api/v1/replay?sensor_id={sid}&val_index=100")
    assert rr.status_code == 200
    assert rr.json()["label"] == "historical replay, not live"
    assert rr.json()["split"] == "validation_only"

    # Optional API key enforcement via env var (secrets.compare_digest).
    monkeypatch.setenv("URBAN_INTEL_API_KEY", "test-secret-123")
    assert tc.get("/api/v1/sensors").status_code == 401
    assert tc.get("/api/v1/sensors", headers={"X-API-Key": "wrong"}).status_code == 401
    assert tc.get("/api/v1/sensors", headers={"X-API-Key": "test-secret-123"}).status_code == 200
