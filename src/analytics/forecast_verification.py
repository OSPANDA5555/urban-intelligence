"""Realized forecast verification: joins stored forecasts to later observed targets only."""

from __future__ import annotations

import math
from typing import Any

from src.storage.repositories import TrafficRepository


def compute_forecast_verification(
    repo: TrafficRepository,
    mode: str,
    source: str,
    sensor_id: str | None = None,
    horizon_minutes: int | None = None,
    limit: int = 5000,
) -> dict[str, Any]:
    """Compute realized MAE, RMSE, and bias on observed target readings only."""
    clauses = ["f.mode = ?", "f.source = ?", "o.observed = 1", "o.speed IS NOT NULL"]
    params: list[Any] = [mode, source]
    if sensor_id is not None:
        clauses.append("f.sensor_id = ?")
        params.append(sensor_id)
    if horizon_minutes is not None:
        clauses.append("f.horizon_minutes = ?")
        params.append(int(horizon_minutes))
    where_sql = " AND ".join(clauses)
    params.append(int(limit))

    sql = f"""
    SELECT
        f.sensor_id,
        f.horizon_minutes,
        f.as_of_utc,
        f.forecast_timestamp_utc,
        f.predicted_speed,
        o.speed AS actual_speed,
        f.unit,
        f.source_timezone,
        f.model_name,
        f.model_version
    FROM forecasts f
    INNER JOIN observations o
        ON o.mode = f.mode
       AND o.source = f.source
       AND o.segment_id = f.sensor_id
       AND o.timestamp_utc = f.forecast_timestamp_utc
    WHERE {where_sql}
    ORDER BY f.forecast_timestamp_utc DESC
    LIMIT ?
    """
    with repo.db.transaction() as conn:
        rows = [dict(r) for r in conn.execute(sql, tuple(params)).fetchall()]

    by_horizon: dict[int, list[float]] = {}
    sq_by_horizon: dict[int, list[float]] = {}
    bias_by_horizon: dict[int, list[float]] = {}
    for r in rows:
        h = int(r["horizon_minutes"])
        err = float(r["predicted_speed"]) - float(r["actual_speed"])
        by_horizon.setdefault(h, []).append(abs(err))
        sq_by_horizon.setdefault(h, []).append(err * err)
        bias_by_horizon.setdefault(h, []).append(err)

    summary_by_horizon: list[dict[str, Any]] = []
    for h in sorted(by_horizon.keys()):
        abs_errs = by_horizon[h]
        sq_errs = sq_by_horizon[h]
        biases = bias_by_horizon[h]
        n = len(abs_errs)
        summary_by_horizon.append(
            {
                "horizon_minutes": h,
                "n_verified": n,
                "mae": round(sum(abs_errs) / n, 4),
                "rmse": round(math.sqrt(sum(sq_errs) / n), 4),
                "mean_bias": round(sum(biases) / n, 4),
            }
        )

    return {
        "mode": mode,
        "source": source,
        "total_verified_pairs": len(rows),
        "observed_targets_only": True,
        "by_horizon": summary_by_horizon,
        "sample_pairs": rows[:25],
    }
