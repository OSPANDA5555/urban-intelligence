"""Phase 8 read-only traffic intelligence API routes (mounted onto the Phase 6 FastAPI app)."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import yaml
from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse

from src.analytics.forecast_verification import compute_forecast_verification
from src.storage.database import Database
from src.storage.repositories import TrafficRepository
from src.utils.config import load_config, resolve_path


def _load_ingestion_cfg() -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = load_config()
    ing_cfg = yaml.safe_load(
        resolve_path(cfg["paths"]["ingestion_config_path"]).read_text(encoding="utf-8")
    )
    return cfg, ing_cfg


def build_traffic_router(verify_api_key_dep: Any, db_path_override: str | None = None) -> APIRouter:
    """Create the /api/v1/traffic router sharing the Phase 6 auth dependency."""
    router = APIRouter(prefix="/api/v1/traffic", tags=["traffic"], dependencies=[Depends(verify_api_key_dep)])

    def _ctx(request: Request) -> tuple[TrafficRepository, dict[str, Any], str, str]:
        cfg, ing_cfg = _load_ingestion_cfg()
        db_path = db_path_override or str(resolve_path(cfg["paths"]["ingestion_db_path"]))
        if not hasattr(request.app.state, "traffic_repo") or db_path_override:
            repo = TrafficRepository(Database(db_path))
            if not db_path_override:
                request.app.state.traffic_repo = repo
        else:
            repo = request.app.state.traffic_repo
        mode = str(ing_cfg["mode"]["active"])
        source = str(ing_cfg["mode"]["source_name"])
        return repo, ing_cfg, mode, source

    def _source_banner(repo: TrafficRepository, ing_cfg: dict[str, Any], mode: str, source: str) -> dict[str, Any]:
        src = repo.get_data_source(source)
        compat = src["compatibility_status"] if src else "uninitialized"
        reason = (
            src["compatibility_reason"]
            if src
            else "No ingestion run completed yet; run `python -m src.ingestion.run`."
        )
        return {
            "mode": mode,
            "mode_label": "historical replay, not live traffic" if mode == "replay" else mode,
            "source": source,
            "unit": str(ing_cfg["mode"]["normalized_unit"]),
            "source_timezone": str(ing_cfg["mode"]["source_timezone"]),
            "compatibility_status": compat,
            "forecasts_enabled": compat == "compatible",
            "compatibility_reason": reason,
        }

    @router.get("/status")
    def traffic_status(request: Request):
        repo, ing_cfg, mode, source = _ctx(request)
        banner = _source_banner(repo, ing_cfg, mode, source)
        wm = repo.get_watermark(mode, source)
        latest_run = repo.get_latest_run(mode, source)
        latest_obs = repo.get_latest_observations(mode, source, limit=1)
        latest_ts = latest_obs[0]["timestamp_utc"] if latest_obs else None
        freshness_status = "unavailable"
        age_minutes: float | None = None
        if latest_ts and latest_run and latest_run.get("virtual_clock_utc"):
            obs_dt = datetime.fromisoformat(latest_ts.replace("Z", "+00:00"))
            ref_dt = datetime.fromisoformat(latest_run["virtual_clock_utc"].replace("Z", "+00:00"))
            age_minutes = round((ref_dt - obs_dt).total_seconds() / 60.0, 2)
            thresh = float(ing_cfg["ingestion"]["freshness_threshold_minutes"])
            freshness_status = "fresh" if age_minutes <= thresh else "stale"
        return {
            **banner,
            "cursor_index": wm["cursor_index"],
            "latest_observation_utc": latest_ts,
            "virtual_clock_utc": latest_run.get("virtual_clock_utc") if latest_run else None,
            "freshness_status": freshness_status,
            "freshness_age_minutes": age_minutes,
            "latest_run": latest_run,
            "sensor_count": len(repo.list_sensors(source)),
        }

    @router.get("/sensors")
    def traffic_sensors(request: Request):
        repo, ing_cfg, mode, source = _ctx(request)
        sensors = repo.list_sensors(source)
        return {
            **_source_banner(repo, ing_cfg, mode, source),
            "count": len(sensors),
            "sensors": sensors,
        }

    @router.get("/latest")
    def traffic_latest(request: Request, limit: int = Query(default=207, ge=1, le=500)):
        repo, ing_cfg, mode, source = _ctx(request)
        rows = repo.get_latest_observations(mode, source, limit=limit)
        engine = request.app.state.engine
        for r in rows:
            if r["observed"] and r["speed"] is not None:
                r["congestion"] = engine.classifier.classify(r["segment_id"], float(r["speed"]))
            else:
                r["congestion"] = {
                    "category": None,
                    "reason": "Missing observation",
                    "basis": engine.classifier.basis,
                    "threshold_version": engine.classifier.threshold_version,
                }
        return {
            **_source_banner(repo, ing_cfg, mode, source),
            "count": len(rows),
            "observations": rows,
        }

    @router.get("/history")
    def traffic_history(
        request: Request,
        sensor_id: str | None = Query(default=None, max_length=32),
        start_utc: str | None = Query(default=None, max_length=40),
        end_utc: str | None = Query(default=None, max_length=40),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ):
        repo, ing_cfg, mode, source = _ctx(request)
        max_days = int(ing_cfg["api_limits"]["max_date_range_days"])
        if start_utc and end_utc:
            try:
                s_dt = datetime.fromisoformat(start_utc.replace("Z", "+00:00"))
                e_dt = datetime.fromisoformat(end_utc.replace("Z", "+00:00"))
            except ValueError:
                return JSONResponse(
                    status_code=422,
                    content={"code": "invalid_date", "message": "Invalid ISO date format.", "request_id": request.state.request_id},
                )
            if e_dt < s_dt or (e_dt - s_dt) > timedelta(days=max_days):
                return JSONResponse(
                    status_code=422,
                    content={
                        "code": "date_range_exceeded",
                        "message": f"Date range must be non-negative and at most {max_days} days.",
                        "request_id": request.state.request_id,
                    },
                )
        rows = repo.get_history(mode, source, sensor_id, start_utc, end_utc, limit, offset)
        return {
            **_source_banner(repo, ing_cfg, mode, source),
            "count": len(rows),
            "limit": limit,
            "offset": offset,
            "observations": rows,
        }

    @router.get("/congestion")
    def traffic_congestion(request: Request):
        repo, ing_cfg, mode, source = _ctx(request)
        engine = request.app.state.engine
        rows = repo.get_latest_observations(mode, source, limit=500)
        counts = {"low": 0, "moderate": 0, "high": 0, "severe": 0, "unavailable": 0}
        for r in rows:
            if r["observed"] and r["speed"] is not None:
                cat = engine.classifier.classify(r["segment_id"], float(r["speed"])).get("category")
                counts[cat if cat in counts else "unavailable"] += 1
            else:
                counts["unavailable"] += 1
        return {
            **_source_banner(repo, ing_cfg, mode, source),
            "timestamp_utc": rows[0]["timestamp_utc"] if rows else None,
            "basis": engine.classifier.basis,
            "threshold_version": engine.classifier.threshold_version,
            "total_sensors": len(rows),
            "counts": counts,
        }

    @router.get("/forecasts")
    def traffic_forecasts(
        request: Request,
        sensor_id: str | None = Query(default=None, max_length=32),
        horizon_minutes: int | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ):
        repo, ing_cfg, mode, source = _ctx(request)
        banner = _source_banner(repo, ing_cfg, mode, source)
        rows = repo.get_forecasts(mode, source, sensor_id, horizon_minutes, limit)
        return {**banner, "count": len(rows), "forecasts": rows}

    @router.get("/anomalies")
    def traffic_anomalies(
        request: Request,
        anomaly_type: str | None = Query(default=None, max_length=32),
        limit: int = Query(default=100, ge=1, le=500),
    ):
        repo, ing_cfg, mode, source = _ctx(request)
        rows = repo.get_anomalies(mode, source, anomaly_type, limit)
        return {
            **_source_banner(repo, ing_cfg, mode, source),
            "count": len(rows),
            "anomalies": rows,
        }

    @router.get("/verification")
    def traffic_verification(
        request: Request,
        sensor_id: str | None = Query(default=None, max_length=32),
        horizon_minutes: int | None = Query(default=None),
        limit: int = Query(default=5000, ge=1, le=5000),
    ):
        repo, ing_cfg, mode, source = _ctx(request)
        res = compute_forecast_verification(repo, mode, source, sensor_id, horizon_minutes, limit)
        return {**_source_banner(repo, ing_cfg, mode, source), **res}

    @router.get("/patterns")
    def traffic_patterns(request: Request):
        from src.analytics.traffic_patterns import compute_traffic_patterns

        repo, ing_cfg, mode, source = _ctx(request)
        res = compute_traffic_patterns(
            source_timezone=str(ing_cfg["mode"]["source_timezone"]),
            unit=str(ing_cfg["mode"]["normalized_unit"]),
        )
        return {**_source_banner(repo, ing_cfg, mode, source), **res}

    return router
