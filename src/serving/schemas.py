"""Strict Pydantic v2 request/response schemas for the Phase 6 API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ErrorResponse(BaseModel):
    code: str
    message: str
    request_id: str


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sensor_id: str = Field(..., min_length=1, max_length=32)
    timestamps: list[str] = Field(..., min_length=1, max_length=64)
    speeds: list[float | None] = Field(..., min_length=1, max_length=64)
    horizon_minutes: int = Field(..., ge=1, le=240)


class MultiHorizonRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sensor_id: str = Field(..., min_length=1, max_length=32)
    timestamps: list[str] = Field(..., min_length=1, max_length=64)
    speeds: list[float | None] = Field(..., min_length=1, max_length=64)


class BatchPredictEnvelope(BaseModel):
    """Validates only the outer envelope so one bad item cannot fail the whole batch."""

    model_config = ConfigDict(extra="forbid")

    items: list[dict[str, Any]] = Field(..., min_length=1)
