"""FastAPI backend serving the Phase 5 selected Urban Intelligence models."""

from __future__ import annotations

import logging
import os
import secrets
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.serving.prediction_engine import (
    ModelUnavailableError,
    PredictionEngine,
    PredictionInputError,
)
from src.serving.schemas import (
    BatchPredictEnvelope,
    MultiHorizonRequest,
    PredictRequest,
)

logger = logging.getLogger(__name__)


def create_app(engine_override: PredictionEngine | None = None) -> FastAPI:
    """Create and configure the FastAPI application with security defaults."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if engine_override is not None:
            app.state.engine = engine_override
        else:
            app.state.engine = PredictionEngine()
        yield

    app = FastAPI(
        title="Urban Intelligence Traffic Forecasting API",
        version="0.6.0",
        lifespan=lifespan,
    )

    # Explicit CORS allowlist from env var (never '*' with credentials).
    raw_origins = os.getenv("URBAN_INTEL_CORS_ORIGINS", "")
    allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip() and o.strip() != "*"]
    if allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=allowed_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "X-API-Key"],
        )

    def _get_engine(request: Request) -> PredictionEngine:
        return request.app.state.engine

    def _verify_api_key(
        request: Request,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> None:
        expected = os.getenv("URBAN_INTEL_API_KEY", "")
        if not expected:
            return
        if not x_api_key or not secrets.compare_digest(x_api_key, expected):
            req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
            raise HTTPException(
                status_code=401,
                detail={"code": "unauthorized", "message": "Invalid or missing API key.", "request_id": req_id},
            )

    @app.middleware("http")
    async def request_context_and_size_limit(request: Request, call_next):
        req_id = str(uuid.uuid4())
        request.state.request_id = req_id

        # Enforce maximum request body size (1 MiB default).
        max_bytes = 1048576
        if hasattr(request.app.state, "engine"):
            max_bytes = int(
                request.app.state.engine.serving_cfg["input_contract"]["max_request_body_bytes"]
            )
        cl = request.headers.get("content-length")
        if cl is not None and cl.isdigit() and int(cl) > max_bytes:
            return JSONResponse(
                status_code=413,
                content={
                    "code": "payload_too_large",
                    "message": f"Request body exceeds maximum size of {max_bytes} bytes.",
                    "request_id": req_id,
                },
            )

        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        return JSONResponse(
            status_code=422,
            content={
                "code": "validation_error",
                "message": "Request payload failed schema validation.",
                "request_id": req_id,
            },
        )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        if isinstance(exc.detail, dict) and "code" in exc.detail:
            return JSONResponse(status_code=exc.status_code, content=exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "code": "http_error",
                "message": str(exc.detail),
                "request_id": req_id,
            },
        )

    @app.exception_handler(Exception)
    async def generic_exception_handler(request: Request, exc: Exception):
        req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        logger.exception("Unhandled error (request_id=%s): %s", req_id, exc)
        return JSONResponse(
            status_code=500,
            content={
                "code": "internal_error",
                "message": "An unexpected internal error occurred.",
                "request_id": req_id,
            },
        )

    @app.get("/health")
    def health(request: Request):
        engine = _get_engine(request)
        return engine.get_health_info()

    @app.get("/ready")
    def ready(request: Request):
        engine = _get_engine(request)
        info = engine.get_health_info()
        if not engine.all_models_ready():
            return JSONResponse(
                status_code=503,
                content={
                    "code": "models_not_ready",
                    "message": "One or more selected production models failed to load.",
                    "request_id": getattr(request.state, "request_id", str(uuid.uuid4())),
                    "models": info["models"],
                },
            )
        return {"status": "ready", "available_horizons": info["available_horizons"]}

    @app.get("/api/v1/models", dependencies=[Depends(_verify_api_key)])
    def list_models(request: Request):
        return _get_engine(request).get_models_metadata()

    @app.get("/api/v1/sensors", dependencies=[Depends(_verify_api_key)])
    def list_sensors(request: Request):
        engine = _get_engine(request)
        return {"count": len(engine.sensor_ids), "sensor_ids": engine.sensor_ids}

    @app.get("/api/v1/replay", dependencies=[Depends(_verify_api_key)])
    def replay(
        request: Request,
        sensor_id: str = Query(..., min_length=1, max_length=32),
        val_index: int = Query(default=100, ge=0),
    ):
        req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        try:
            res = _get_engine(request).get_validation_replay(sensor_id, val_index)
            return {**res, "request_id": req_id}
        except PredictionInputError as exc:
            status_code = 404 if exc.code == "unknown_sensor" else 422
            return JSONResponse(
                status_code=status_code,
                content={"code": exc.code, "message": exc.message, "request_id": req_id},
            )

    @app.post("/api/v1/predict", dependencies=[Depends(_verify_api_key)])
    def predict(request: Request, payload: PredictRequest):
        req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        try:
            res = _get_engine(request).predict_single(
                payload.sensor_id,
                payload.timestamps,
                payload.speeds,
                payload.horizon_minutes,
            )
            return {**res, "request_id": req_id}
        except PredictionInputError as exc:
            return JSONResponse(
                status_code=422,
                content={"code": exc.code, "message": exc.message, "request_id": req_id},
            )
        except ModelUnavailableError as exc:
            return JSONResponse(
                status_code=503,
                content={"code": "model_unavailable", "message": str(exc), "request_id": req_id},
            )

    @app.post("/api/v1/predict/multiple", dependencies=[Depends(_verify_api_key)])
    def predict_multiple(request: Request, payload: MultiHorizonRequest):
        req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        try:
            res = _get_engine(request).predict_multiple(
                payload.sensor_id, payload.timestamps, payload.speeds
            )
            return {**res, "request_id": req_id}
        except PredictionInputError as exc:
            return JSONResponse(
                status_code=422,
                content={"code": exc.code, "message": exc.message, "request_id": req_id},
            )

    @app.post("/api/v1/predict/batch", dependencies=[Depends(_verify_api_key)])
    def predict_batch(request: Request, envelope: BatchPredictEnvelope):
        req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        engine = _get_engine(request)
        max_batch = int(engine.serving_cfg["input_contract"]["max_batch_size"])
        if len(envelope.items) > max_batch:
            return JSONResponse(
                status_code=413,
                content={
                    "code": "batch_too_large",
                    "message": f"Batch size {len(envelope.items)} exceeds maximum {max_batch}.",
                    "request_id": req_id,
                },
            )

        results: list[dict[str, Any]] = []
        for idx, raw_item in enumerate(envelope.items):
            try:
                item = PredictRequest.model_validate(raw_item)
                pred = engine.predict_single(
                    item.sensor_id, item.timestamps, item.speeds, item.horizon_minutes
                )
                results.append({"index": idx, "status": "ok", "prediction": pred})
            except PredictionInputError as exc:
                results.append(
                    {"index": idx, "status": "error", "code": exc.code, "message": exc.message}
                )
            except ModelUnavailableError as exc:
                results.append(
                    {"index": idx, "status": "error", "code": "model_unavailable", "message": str(exc)}
                )
            except Exception:
                results.append(
                    {
                        "index": idx,
                        "status": "error",
                        "code": "validation_error",
                        "message": "Item failed schema validation.",
                    }
                )

        return {"request_id": req_id, "count": len(results), "results": results}

    # Mount Phase 8 read-only traffic intelligence routes (preserves all Phase 6 endpoints).
    from src.serving.traffic_api import build_traffic_router

    app.include_router(build_traffic_router(_verify_api_key))

    return app


# Default ASGI app entrypoint (`uvicorn src.serving.api:app --host 127.0.0.1 --port 8000`)
app = create_app()
