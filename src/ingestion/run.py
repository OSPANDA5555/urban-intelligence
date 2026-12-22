"""Separate CLI ingestion worker process (never runs inside FastAPI).

Usage:
    .venv/bin/python -m src.ingestion.run --steps 20
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import time
import uuid
from typing import Any

import yaml

from src.forecasting.continuous_forecasting import ContinuousForecaster
from src.ingestion.ingestion_pipeline import IngestionPipeline
from src.ingestion.providers.replay_provider import MetrLaReplayProvider
from src.serving.prediction_engine import PredictionEngine
from src.storage.database import Database
from src.storage.repositories import TrafficRepository
from src.utils.config import load_config, resolve_path

logger = logging.getLogger(__name__)
JOB_NAME = "urban_intelligence_ingestion_worker"


def run_worker(steps: int = 1, sleep_seconds: float = 0.0, skip_forecast: bool = False) -> dict[str, Any]:
    cfg = load_config()
    ing_cfg = yaml.safe_load(resolve_path(cfg["paths"]["ingestion_config_path"]).read_text(encoding="utf-8"))
    db = Database(resolve_path(cfg["paths"]["ingestion_db_path"]))
    repo = TrafficRepository(db)

    mode = str(ing_cfg["mode"]["active"])
    source_name = str(ing_cfg["mode"]["source_name"])
    if mode != "replay":
        raise RuntimeError(
            f"Mode {mode!r} is not configured with a live provider in Stage 2. Use mode='replay'."
        )

    owner_id = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
    lease_ttl = int(ing_cfg["ingestion"]["lease_ttl_seconds"])
    if not repo.acquire_lease(JOB_NAME, owner_id, ttl_seconds=lease_ttl):
        logger.warning("Another ingestion worker holds lease %s; exiting.", JOB_NAME)
        return {"status": "skipped_lease_held", "steps_completed": 0}

    stop_requested = False

    def _handle_stop(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        logger.info("Received signal %s; shutting down gracefully after current step.", signum)
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    run_id = repo.start_run(mode, source_name)
    total_fetched = 0
    total_stored = 0
    total_rejected = 0
    total_forecasts = 0
    last_virtual_clock: str | None = None
    completed = 0

    try:
        provider = MetrLaReplayProvider(
            source_name=source_name,
            source_timezone=str(ing_cfg["mode"]["source_timezone"]),
            native_unit=str(ing_cfg["mode"]["native_unit"]),
            retention_days=int(ing_cfg["ingestion"]["retention_days"]),
        )
        engine = PredictionEngine()
        pipeline = IngestionPipeline(repo, provider, engine.valid_sensors, ing_cfg)
        gate = pipeline.initialize_metadata()
        forecaster = ContinuousForecaster(repo, engine, ing_cfg)

        for _ in range(steps):
            if stop_requested:
                break
            # Renew lease every step so long runs stay locked.
            repo.acquire_lease(JOB_NAME, owner_id, ttl_seconds=lease_ttl)
            res = pipeline.ingest_one_step()
            if res["fetched"] == 0:
                logger.info("Replay exhausted at cursor=%s.", res["cursor_index"])
                break
            total_fetched += res["fetched"]
            total_stored += res["stored"]
            total_rejected += res["rejected"]
            last_virtual_clock = res["virtual_clock_utc"]
            if not skip_forecast and gate.compatible and last_virtual_clock:
                fc_count = forecaster.forecast_for_timestamp(
                    mode=mode,
                    source=source_name,
                    as_of_utc=last_virtual_clock,
                    sensor_ids=res["sensor_ids"],
                    source_timezone=provider.source_timezone,
                    unit=provider.normalized_unit,
                )
                total_forecasts += fc_count
            completed += 1
            if sleep_seconds > 0 and not stop_requested:
                time.sleep(sleep_seconds)

        status = "interrupted" if stop_requested else "success"
        repo.finish_run(
            run_id=run_id,
            status=status,
            records_fetched=total_fetched,
            records_stored=total_stored,
            records_rejected=total_rejected,
            forecasts_created=total_forecasts,
            virtual_clock_utc=last_virtual_clock,
        )
        return {
            "status": status,
            "run_id": run_id,
            "steps_completed": completed,
            "records_fetched": total_fetched,
            "records_stored": total_stored,
            "records_rejected": total_rejected,
            "forecasts_created": total_forecasts,
            "virtual_clock_utc": last_virtual_clock,
        }
    except Exception as exc:
        logger.exception("Ingestion worker failed: %s", exc)
        repo.finish_run(
            run_id=run_id,
            status="failed",
            records_fetched=total_fetched,
            records_stored=total_stored,
            records_rejected=total_rejected,
            forecasts_created=total_forecasts,
            virtual_clock_utc=last_virtual_clock,
            error_message=str(exc),
        )
        raise
    finally:
        repo.release_lease(JOB_NAME, owner_id)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Urban Intelligence Phase 8 ingestion worker")
    parser.add_argument("--steps", type=int, default=1, help="Number of 5-min replay steps to ingest")
    parser.add_argument("--sleep", type=float, default=0.0, help="Seconds to pause between steps")
    parser.add_argument("--skip-forecast", action="store_true", help="Ingest observations only")
    args = parser.parse_args()

    result = run_worker(steps=args.steps, sleep_seconds=args.sleep, skip_forecast=args.skip_forecast)
    print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
