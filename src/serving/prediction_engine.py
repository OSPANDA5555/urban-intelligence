"""Reusable production prediction engine (independent of FastAPI).

Loads ONLY the selected Phase 5 production artifacts once at startup, verifies
SHA-256 before every load (fail-closed), reuses Phase 2 causal imputation and
temporal feature extraction, and never accesses the test split.
"""

from __future__ import annotations

import json
import logging
import math
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import yaml

from src.features.temporal_features import extract_temporal_features
from src.models.artifacts.model_registry import load_model_artifact
from src.preprocessing.missing_values import convert_missing_codes_to_nan, impute_causal
from src.serving.congestion import CongestionClassifier
from src.utils.config import PROJECT_ROOT, get_project_paths, load_config, resolve_path

logger = logging.getLogger(__name__)


class PredictionInputError(ValueError):
    """Raised when a client prediction request violates the API input contract."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class ModelUnavailableError(RuntimeError):
    """Raised when the requested horizon's model failed to load or is missing."""


class PredictionEngine:
    """Thread-safe inference engine serving verified Phase 5 production models."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        serving_config_path: str | Path | None = None,
        manifest_path_override: str | Path | None = None,
    ) -> None:
        self.cfg = load_config(config_path)
        paths = get_project_paths(self.cfg)
        self.models_root = paths["phase5_models_dir"]
        self.processed_dir = paths["processed_dir"] / "metr-la"

        s_cfg_path = (
            Path(serving_config_path)
            if serving_config_path is not None
            else PROJECT_ROOT / "configs" / "serving.yaml"
        )
        self.serving_cfg = yaml.safe_load(s_cfg_path.read_text(encoding="utf-8"))

        manifest_path = (
            Path(manifest_path_override)
            if manifest_path_override is not None
            else resolve_path(self.cfg["paths"]["production_manifest_path"])
        )
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        cong_path = resolve_path(self.cfg["paths"]["congestion_reference_path"])
        self.congestion_ref = json.loads(cong_path.read_text(encoding="utf-8"))
        self.classifier = CongestionClassifier(self.congestion_ref)

        self.sensor_train_mean: dict[str, float] = {
            str(k): float(v)
            for k, v in self.congestion_ref["sensor_train_mean"].items()
        }
        self.sensor_train_std: dict[str, float] = {
            str(k): float(v)
            for k, v in self.congestion_ref["sensor_train_std"].items()
        }
        self.valid_sensors: set[str] = set(self.manifest["sensor_ids"])
        self.sensor_ids: list[str] = list(self.manifest["sensor_ids"])
        self.sensor_to_idx: dict[str, int] = {
            sid: i for i, sid in enumerate(self.sensor_ids)
        }

        self.window_length = int(self.serving_cfg["input_contract"]["window_length"])
        self.sampling_min = int(self.serving_cfg["input_contract"]["sampling_interval_minutes"])
        self.max_ffill_gap = int(self.serving_cfg["input_contract"]["max_ffill_gap"])
        self.max_missing_fraction = float(self.serving_cfg["input_contract"]["max_missing_fraction"])
        self.am_peak = self.manifest["preprocessing"]["am_peak_hours"]
        self.pm_peak = self.manifest["preprocessing"]["pm_peak_hours"]
        self.lag_steps = [int(x) for x in self.manifest["feature_spec"]["lag_steps"]]
        self.roll_windows_min = [int(x) for x in self.manifest["feature_spec"]["rolling_window_minutes"]]
        self.expected_feature_names = list(self.manifest["feature_spec"]["feature_names"])

        self.models: dict[int, Any] = {}
        self.model_status: dict[int, dict[str, Any]] = {}
        self.conformal_by_horizon: dict[str, dict[str, Any]] = self.manifest.get(
            "conformal_intervals", {}
        )
        self.startup_rss_mb: float = 0.0
        self._load_all_selected_models()

        # Lazy-loaded read-only validation replay buffers (never touches test split!).
        self._replay_cache: dict[str, Any] | None = None

    def _load_all_selected_models(self) -> None:
        proc = psutil.Process(os.getpid())
        for h_str, entry in self.manifest["models"].items():
            h_min = int(h_str)
            meta_path = resolve_path(entry["metadata_path_rel"])
            try:
                model, meta = load_model_artifact(meta_path, self.models_root)
                # Verify artifact SHA-256 matches production manifest as well.
                if meta["artifact_sha256"] != entry["artifact_sha256"]:
                    raise ValueError(
                        f"Manifest SHA-256 mismatch for horizon {h_min}m "
                        f"(manifest={entry['artifact_sha256']}, metadata={meta['artifact_sha256']})"
                    )
                if list(meta.get("feature_names", [])) != self.expected_feature_names:
                    raise ValueError(f"Feature name mismatch for horizon {h_min}m.")

                self.models[h_min] = model
                self.model_status[h_min] = {
                    "model_name": entry["model_name"],
                    "model_type": entry["model_type"],
                    "model_version": entry["model_version"],
                    "horizon_minutes": h_min,
                    "horizon_steps": int(entry["horizon_steps"]),
                    "status": "ready",
                    "artifact_sha256": entry["artifact_sha256"],
                }
                logger.info("Loaded verified model %s (h=%dm)", entry["model_name"], h_min)
            except Exception as exc:
                logger.error("Failed to load model for horizon %dm: %s", h_min, exc)
                self.model_status[h_min] = {
                    "model_name": entry["model_name"],
                    "model_type": entry["model_type"],
                    "model_version": entry["model_version"],
                    "horizon_minutes": h_min,
                    "horizon_steps": int(entry["horizon_steps"]),
                    "status": "unavailable",
                    "error": "Artifact verification or load failed.",
                }
        self.startup_rss_mb = round(proc.memory_info().rss / (1024 ** 2), 2)
        logger.info("PredictionEngine startup RSS: %.2f MB", self.startup_rss_mb)

    def available_horizons(self) -> list[int]:
        return sorted(self.models.keys())

    def all_models_ready(self) -> bool:
        expected = len(self.manifest["models"])
        return expected > 0 and len(self.models) == expected

    def get_health_info(self) -> dict[str, Any]:
        return {
            "status": "ok" if self.available_horizons() else "degraded",
            "app_version": self.serving_cfg["app"]["version"],
            "available_horizons": self.available_horizons(),
            "startup_rss_mb": self.startup_rss_mb,
            "models": {
                str(h): {
                    "model_name": s["model_name"],
                    "model_version": s["model_version"],
                    "status": s["status"],
                }
                for h, s in sorted(self.model_status.items())
            },
        }

    def get_models_metadata(self) -> dict[str, Any]:
        """Return safe public metadata (no filesystem paths or internals)."""
        return {
            "dataset": self.manifest["dataset"],
            "dataset_license_status": self.manifest["dataset_license_status"],
            "input_contract": {
                "window_length": self.window_length,
                "sampling_interval_minutes": self.sampling_min,
                "required_feature_count": len(self.expected_feature_names),
                "feature_names": self.expected_feature_names,
                "timezone_note": self.serving_cfg["input_contract"]["timezone_note"],
            },
            "limitations": list(self.manifest.get("limitations", [])),
            "models": [
                {
                    "model_name": s["model_name"],
                    "model_type": s["model_type"],
                    "model_version": s["model_version"],
                    "horizon_minutes": s["horizon_minutes"],
                    "horizon_steps": s["horizon_steps"],
                    "status": s["status"],
                    "artifact_sha256": s.get("artifact_sha256"),
                }
                for _, s in sorted(self.model_status.items())
            ],
        }

    def _validate_and_build_features(
        self,
        sensor_id: str,
        timestamps_raw: list[str],
        speeds_raw: list[float | None],
    ) -> tuple[np.ndarray, datetime, float, list[str]]:
        if sensor_id not in self.valid_sensors:
            raise PredictionInputError(
                "unknown_sensor",
                f"Unknown sensor_id '{sensor_id}'. Must be one of the 207 METR-LA training sensors.",
            )
        if len(timestamps_raw) != self.window_length:
            raise PredictionInputError(
                "invalid_window_length",
                f"Expected exactly {self.window_length} timestamps, got {len(timestamps_raw)}.",
            )
        if len(speeds_raw) != self.window_length:
            raise PredictionInputError(
                "invalid_window_length",
                f"Expected exactly {self.window_length} speeds, got {len(speeds_raw)}.",
            )

        # Parse and validate strictly increasing, uniformly spaced timestamps.
        parsed_ts: list[datetime] = []
        for idx, raw in enumerate(timestamps_raw):
            try:
                parsed_ts.append(datetime.fromisoformat(raw))
            except Exception as exc:
                raise PredictionInputError(
                    "invalid_timestamp",
                    f"Invalid ISO-8601 timestamp at index {idx}: '{raw}'.",
                ) from exc

        expected_delta = timedelta(minutes=self.sampling_min)
        for idx in range(1, len(parsed_ts)):
            diff = parsed_ts[idx] - parsed_ts[idx - 1]
            if diff <= timedelta(0):
                raise PredictionInputError(
                    "non_increasing_timestamps",
                    f"Timestamps must be strictly increasing (index {idx - 1} -> {idx}).",
                )
            if diff != expected_delta:
                raise PredictionInputError(
                    "irregular_timestamps",
                    f"Expected {self.sampling_min}-minute spacing between timestamps, got {diff} at index {idx}.",
                )

        # Validate raw speeds (reject 0 and negative; null represents missing).
        cleaned_vals: list[float] = []
        missing_count = 0
        for idx, val in enumerate(speeds_raw):
            if val is None:
                cleaned_vals.append(np.nan)
                missing_count += 1
                continue
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                raise PredictionInputError(
                    "invalid_speed_type",
                    f"Speed at index {idx} must be a positive number or null.",
                )
            fval = float(val)
            if not math.isfinite(fval):
                raise PredictionInputError(
                    "non_finite_speed",
                    f"Speed at index {idx} must be finite (no NaN or Infinity).",
                )
            if fval <= 0.0:
                raise PredictionInputError(
                    "zero_or_negative_speed",
                    f"Speed at index {idx} is {fval}. Zero and negative speeds are rejected; send null for missing readings.",
                )
            cleaned_vals.append(fval)

        missing_frac = missing_count / self.window_length
        if missing_frac > self.max_missing_fraction:
            raise PredictionInputError(
                "too_many_missing_values",
                f"Missing fraction {missing_frac:.2%} exceeds maximum allowed {self.max_missing_fraction:.0%}.",
            )

        # Reuse Phase 2 missing-value conversion + causal forward-fill.
        dt_index = pd.DatetimeIndex(parsed_ts)
        df_raw = pd.DataFrame({sensor_id: cleaned_vals}, index=dt_index)
        df_nan, observed_mask = convert_missing_codes_to_nan(df_raw, missing_codes=[])
        df_imp, imputed_mask = impute_causal(
            df_nan,
            max_ffill_gap=self.max_ffill_gap,
            allow_train_only_interpolation=False,
        )
        imputed_fraction = float(imputed_mask.mean())
        warnings: list[str] = []
        if missing_count > 0:
            warnings.append(
                f"{missing_count}/{self.window_length} input reading(s) were null; causal forward-fill applied (max gap {self.max_ffill_gap})."
            )
        if bool(np.isnan(df_imp.iloc[-1, 0])):
            warnings.append("Latest speed reading remains NaN after causal forward-fill.")

        # Reuse Phase 2 temporal feature extraction.
        tf = extract_temporal_features(
            dt_index,
            am_peak_hours=self.am_peak,
            pm_peak_hours=self.pm_peak,
            sampling_interval_minutes=float(self.sampling_min),
        )

        # Build exact 23-feature row matching training order at anchor t = -1.
        s_arr = df_imp[sensor_id].to_numpy(dtype=np.float32)
        t_pos = len(s_arr) - 1
        feat: list[float] = [float(s_arr[t_pos])]
        for lag in self.lag_steps:
            feat.append(float(s_arr[t_pos - lag]))

        # Trailing rolling stats (same ddof=0 & min_periods=1 as Phase 3 trainer).
        for win_min in self.roll_windows_min:
            steps = max(1, int(round(win_min / self.sampling_min)))
            slice_w = pd.Series(s_arr).rolling(window=steps, min_periods=1, center=False)
            feat.append(float(slice_w.mean().iloc[t_pos]))
            std_val = slice_w.std(ddof=0).iloc[t_pos]
            feat.append(0.0 if not math.isfinite(float(std_val)) else float(std_val))
            feat.append(float(slice_w.min().iloc[t_pos]))
            feat.append(float(slice_w.max().iloc[t_pos]))

        for tcol in (
            "sin_time_of_day",
            "cos_time_of_day",
            "sin_dow",
            "cos_dow",
            "is_weekend",
            "is_peak_hour",
        ):
            feat.append(float(tf[tcol].iloc[t_pos]))

        feat.append(1.0 if bool(observed_mask[t_pos, 0]) else 0.0)
        feat.append(self.sensor_train_mean[sensor_id])
        feat.append(self.sensor_train_std[sensor_id])

        X = np.asarray([feat], dtype=np.float32)
        return X, parsed_ts[-1], round(imputed_fraction, 4), warnings

    def _predict_from_features(
        self,
        sensor_id: str,
        X: np.ndarray,
        as_of: datetime,
        horizon_minutes: int,
        imputed_fraction: float,
        warnings: list[str],
    ) -> dict[str, Any]:
        h_min = int(horizon_minutes)
        if h_min not in self.models:
            if h_min in self.model_status:
                raise ModelUnavailableError(
                    f"Model for horizon {h_min}m is currently unavailable."
                )
            raise PredictionInputError(
                "unsupported_horizon",
                f"Unsupported horizon {h_min}m. Supported horizons: {sorted(self.model_status.keys())}.",
            )

        model = self.models[h_min]
        status = self.model_status[h_min]
        pred_speed = float(model.predict(X)[0])
        forecast_ts = (as_of + timedelta(minutes=h_min)).isoformat()
        congestion = self.classifier.classify(sensor_id, pred_speed)

        result: dict[str, Any] = {
            "sensor_id": sensor_id,
            "horizon_minutes": h_min,
            "as_of": as_of.isoformat(),
            "forecast_timestamp": forecast_ts,
            "timezone_note": self.serving_cfg["input_contract"]["timezone_note"],
            "predicted_speed": round(pred_speed, 2),
            "congestion": congestion,
            "model_name": status["model_name"],
            "model_version": status["model_version"],
            "imputed_fraction": imputed_fraction,
            "warnings": list(warnings),
        }

        if bool(self.serving_cfg["uncertainty"].get("include_conformal_intervals", True)):
            level = str(self.serving_cfg["uncertainty"].get("default_nominal_level", "90%"))
            h_conf = self.conformal_by_horizon.get(str(h_min), {}).get(level)
            if h_conf is not None:
                radius = float(h_conf["conformal_radius"])
                result["prediction_interval"] = {
                    "method": "split_conformal_validation",
                    "nominal_level": level,
                    "measured_validation_coverage": h_conf["empirical_coverage"],
                    "lower": round(pred_speed - radius, 2),
                    "upper": round(pred_speed + radius, 2),
                }
        return result

    def predict_single(
        self,
        sensor_id: str,
        timestamps: list[str],
        speeds: list[float | None],
        horizon_minutes: int,
    ) -> dict[str, Any]:
        X, as_of, imp_frac, warnings = self._validate_and_build_features(
            sensor_id, timestamps, speeds
        )
        return self._predict_from_features(
            sensor_id, X, as_of, horizon_minutes, imp_frac, warnings
        )

    def predict_multiple(
        self,
        sensor_id: str,
        timestamps: list[str],
        speeds: list[float | None],
    ) -> dict[str, Any]:
        X, as_of, imp_frac, warnings = self._validate_and_build_features(
            sensor_id, timestamps, speeds
        )
        forecasts = [
            self._predict_from_features(sensor_id, X, as_of, h, imp_frac, warnings)
            for h in self.available_horizons()
        ]
        return {
            "sensor_id": sensor_id,
            "as_of": as_of.isoformat(),
            "forecasts": forecasts,
        }

    def get_validation_replay(
        self,
        sensor_id: str,
        val_index: int = 100,
    ) -> dict[str, Any]:
        """Read-only historical replay from processed VALIDATION data (never test)."""
        if sensor_id not in self.valid_sensors:
            raise PredictionInputError(
                "unknown_sensor", f"Unknown sensor_id '{sensor_id}'."
            )
        if self._replay_cache is None:
            p2_manifest = json.loads((self.processed_dir / "manifest.json").read_text())
            val_info = p2_manifest["splits"]["val"]
            scaler = json.loads((self.processed_dir / "scaler.json").read_text())
            ts_all = np.load(self.processed_dir / "timestamps.npy", allow_pickle=False)
            self._replay_cache = {
                "targets_raw": np.load(self.processed_dir / "targets_raw_val.npy"),
                "observed_mask": np.load(self.processed_dir / "observed_mask_val.npy"),
                "timestamps": ts_all[val_info["start_index"] : val_info["end_index_exclusive"]],
                "scaler_mean": float(scaler["params"]["mean"]),
            }

        cache = self._replay_cache
        n_rows = len(cache["timestamps"])
        max_h_steps = 12
        if val_index < self.window_length - 1 or val_index >= n_rows - max_h_steps:
            raise PredictionInputError(
                "invalid_replay_index",
                f"val_index must be in [{self.window_length - 1}, {n_rows - max_h_steps - 1}].",
            )

        s_idx = self.sensor_to_idx[sensor_id]
        start = val_index - self.window_length + 1
        end = val_index + 1
        ts_win = [str(t) for t in cache["timestamps"][start:end]]
        raw_vals = cache["targets_raw"][start:end, s_idx]
        obs_vals = cache["observed_mask"][start:end, s_idx]
        speeds_win: list[float | None] = [
            float(v) if (bool(o) and math.isfinite(float(v)) and float(v) > 0.0) else None
            for v, o in zip(raw_vals, obs_vals)
        ]

        multi = self.predict_multiple(sensor_id, ts_win, speeds_win)
        for item in multi["forecasts"]:
            step = item["horizon_minutes"] // self.sampling_min
            t_idx = val_index + step
            if bool(cache["observed_mask"][t_idx, s_idx]) and math.isfinite(
                float(cache["targets_raw"][t_idx, s_idx])
            ):
                item["actual_observed_speed"] = round(
                    float(cache["targets_raw"][t_idx, s_idx]), 2
                )
            else:
                item["actual_observed_speed"] = None

        return {
            "label": "historical replay, not live",
            "split": "validation_only",
            "input_window": {
                "timestamps": ts_win,
                "speeds": speeds_win,
            },
            **multi,
        }
