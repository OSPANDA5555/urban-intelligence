"""Phase 3 experiment runner: validation-only training/tuning + gated one-shot test."""

from __future__ import annotations

import csv
import json
import logging
import os
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.models.artifacts.model_registry import load_model_artifact, save_model_artifact
from src.models.baseline.historical_average import HistoricalAverageBaseline
from src.models.baseline.histogram_gradient_boosting import HistGradientBoostingModel
from src.models.baseline.linear_regression import LinearRegressionModel
from src.models.baseline.persistence import PersistenceBaseline
from src.models.baseline.random_forest import RandomForestModel
from src.models.baseline.xgboost_model import XGBoostModel
from src.models.evaluation.feature_importance import compute_grouped_permutation_importance
from src.models.evaluation.metrics import (
    compute_improvement_over_persistence,
    compute_masked_metrics,
)
from src.models.evaluation.model_comparison import (
    build_comparison_table,
    save_validation_plots,
)
from src.models.evaluation.residual_analysis import (
    analyze_sensor_errors,
    summarize_residuals,
)
from src.models.evaluation.test_gate import (
    check_test_gate_before_run,
    freeze_selected_configs,
)
from src.models.training.trainer import (
    build_tabular_split,
    compute_train_sensor_stats,
    get_feature_names_and_groups,
    load_phase2_artifacts,
)
from src.utils.config import PROJECT_ROOT, get_project_paths, load_config
from src.utils.preprocessing_config import minutes_to_steps

logger = logging.getLogger(__name__)

DEFAULT_MODEL_CONFIG_PATH = PROJECT_ROOT / "configs" / "model_training.yaml"


def load_model_training_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path is not None else DEFAULT_MODEL_CONFIG_PATH
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Model training config not found: {cfg_path}")
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML mapping in {cfg_path}")
    return data


def _append_experiment_log(log_path: Path, row: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "experiment_id",
        "phase",
        "split",
        "model",
        "horizon_minutes",
        "horizon_steps",
        "status",
        "reason",
        "train_seconds",
        "predict_ms",
        "mae",
        "rmse",
        "r2",
        "mape_pct",
        "n_evaluated",
        "n_excluded_missing",
        "hyperparameters",
        "dataset_fingerprint",
        "random_seed",
    ]
    write_header = not log_path.is_file()
    with log_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def _resolve_n_jobs(max_n_jobs: int) -> int:
    cpus = os.cpu_count() or 2
    return max(1, min(int(max_n_jobs), max(1, cpus // 2)))


def run_validation_phase(
    config_path: str | Path | None = None,
    model_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run baselines, tuning, artifact saving, analysis, and freeze selected configs.

    Strictly NEVER accesses the test split!
    """
    tracemalloc.start()
    t_global = time.perf_counter()

    cfg = load_config(config_path)
    m_cfg = load_model_training_config(model_config_path)
    paths = get_project_paths(cfg)
    models_root = paths["models_dir"]
    reports_dir = paths["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    log_path = reports_dir / "experiment_log.csv"

    dataset_name = m_cfg["experiment"]["dataset"]
    seed = int(m_cfg["experiment"]["random_seed"])
    np.random.seed(seed)

    p2 = load_phase2_artifacts(dataset_name, config=cfg)
    manifest = p2["manifest"]
    scaler = p2["scaler"]
    sensor_ids = p2["sensor_ids"]
    timestamps = p2["timestamps"]
    fingerprint = p2["fingerprint"]

    sampling_min = float(manifest["validation_summary"]["measured_interval_minutes"])
    horizons_min = [int(h) for h in m_cfg["horizons"]["minutes"]]
    horizon_steps_map = {h: minutes_to_steps(h, sampling_min) for h in horizons_min}

    p2_cfg = manifest["preprocessing_config"]
    am_peak = p2_cfg["timestamps"]["am_peak_hours"]
    pm_peak = p2_cfg["timestamps"]["pm_peak_hours"]

    feat_cfg = m_cfg["features"]
    lag_steps = [int(l) for l in feat_cfg["lag_steps"]]
    roll_mins = [int(w) for w in feat_cfg["rolling_window_minutes"]]
    include_sensor_stats = bool(feat_cfg["include_sensor_stats"])
    include_latest_obs = bool(feat_cfg["include_latest_observed_flag"])
    feature_names, feature_groups = get_feature_names_and_groups(
        lag_steps, roll_mins, include_sensor_stats, include_latest_obs
    )

    budget = m_cfg["compute_budget"]
    n_jobs = _resolve_n_jobs(int(budget["max_n_jobs"]))
    max_trials = int(budget["max_trials_per_model_horizon"])
    min_speed_mape = float(m_cfg["evaluation"]["min_speed_for_mape"])
    min_sensor_samples = int(m_cfg["evaluation"]["min_sensor_observed_samples"])
    perm_repeats = int(m_cfg["evaluation"]["permutation_repeats"])

    # Compute per-sensor stats STRICTLY from observed training targets.
    train_slice = p2["splits"]["train"]
    val_slice = p2["splits"]["val"]
    s_mean, s_std = compute_train_sensor_stats(
        train_slice["targets_raw"], train_slice["observed_mask"]
    )
    train_info = manifest["splits"]["train"]
    val_info = manifest["splits"]["val"]
    train_ts = timestamps[train_info["start_index"] : train_info["end_index_exclusive"]]
    val_ts = timestamps[val_info["start_index"] : val_info["end_index_exclusive"]]

    # Per-sensor missing rates from Phase 2 observed masks (train+val+test audit reference).
    sensor_missing_rates = {
        sid: float((~p2["splits"]["train"]["observed_mask"][:, i]).mean())
        for i, sid in enumerate(sensor_ids)
    }

    all_val_records: list[dict[str, Any]] = []
    selected_models: dict[str, Any] = {}
    best_preds_by_horizon: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    perm_importance_by_horizon: dict[int, dict[str, Any]] = {}
    sensor_eval_by_horizon: dict[int, dict[str, Any]] = {}
    residual_summary_by_horizon: dict[int, dict[str, Any]] = {}
    excluded_rows_report: dict[str, Any] = {}
    exp_counter = 0

    for h_min in horizons_min:
        h_steps = horizon_steps_map[h_min]
        logger.info("=== Horizon %d min (%d steps) ===", h_min, h_steps)

        # Build shared validation matrix (IDENTICAL row set for every model).
        val_data = build_tabular_split(
            split_features=val_slice["features"],
            split_targets_raw=val_slice["targets_raw"],
            split_observed_mask=val_slice["observed_mask"],
            split_timestamps_str=val_ts,
            scaler=scaler,
            horizon_steps=h_steps,
            lag_steps=lag_steps,
            rolling_window_minutes=roll_mins,
            sampling_interval_minutes=sampling_min,
            sensor_train_mean=s_mean,
            sensor_train_std=s_std,
            am_peak_hours=am_peak,
            pm_peak_hours=pm_peak,
            include_sensor_stats=include_sensor_stats,
            include_latest_observed_flag=include_latest_obs,
            max_timestamps=int(budget["max_val_timestamps_tuning"]),
        )
        # Build train matrices for linear/GBDT and smaller subset for RF.
        train_gbdt = build_tabular_split(
            split_features=train_slice["features"],
            split_targets_raw=train_slice["targets_raw"],
            split_observed_mask=train_slice["observed_mask"],
            split_timestamps_str=train_ts,
            scaler=scaler,
            horizon_steps=h_steps,
            lag_steps=lag_steps,
            rolling_window_minutes=roll_mins,
            sampling_interval_minutes=sampling_min,
            sensor_train_mean=s_mean,
            sensor_train_std=s_std,
            am_peak_hours=am_peak,
            pm_peak_hours=pm_peak,
            include_sensor_stats=include_sensor_stats,
            include_latest_observed_flag=include_latest_obs,
            max_timestamps=int(budget["max_train_timestamps_linear_and_gbdt"]),
        )
        train_rf = build_tabular_split(
            split_features=train_slice["features"],
            split_targets_raw=train_slice["targets_raw"],
            split_observed_mask=train_slice["observed_mask"],
            split_timestamps_str=train_ts,
            scaler=scaler,
            horizon_steps=h_steps,
            lag_steps=lag_steps,
            rolling_window_minutes=roll_mins,
            sampling_interval_minutes=sampling_min,
            sensor_train_mean=s_mean,
            sensor_train_std=s_std,
            am_peak_hours=am_peak,
            pm_peak_hours=pm_peak,
            include_sensor_stats=include_sensor_stats,
            include_latest_observed_flag=include_latest_obs,
            max_timestamps=int(budget["max_train_timestamps_rf"]),
        )

        excluded_rows_report[str(h_min)] = {
            "train_gbdt_candidates": train_gbdt.n_total_candidate_rows,
            "train_gbdt_excluded_missing": train_gbdt.n_excluded_missing_targets,
            "train_rf_candidates": train_rf.n_total_candidate_rows,
            "train_rf_excluded_missing": train_rf.n_excluded_missing_targets,
            "val_candidates": val_data.n_total_candidate_rows,
            "val_excluded_missing": val_data.n_excluded_missing_targets,
        }

        horizon_results: list[dict[str, Any]] = []
        fitted_models: dict[str, tuple[Any, np.ndarray, dict[str, Any]]] = {}

        def _record_and_save(
            model_name: str,
            model_obj: Any,
            preds: np.ndarray,
            params: dict[str, Any],
            train_sec: float,
            pred_ms: float,
            status: str = "success",
            reason: str = "",
        ) -> None:
            nonlocal exp_counter
            exp_counter += 1
            metrics = compute_masked_metrics(
                val_data.y_original,
                preds,
                observed_mask=val_data.y_observed_mask,
                min_speed_for_mape=min_speed_mape,
            )
            meta = {
                "target_definition": f"raw_speed_at_t_plus_{h_steps}_steps_{h_min}min",
                "feature_names": feature_names,
                "hyperparameters": params,
                "validation_metrics": metrics,
                "preprocessing_config_ref": "configs/preprocessing.yaml",
                "model_version": "phase3-v1",
                "random_seed": seed,
                "train_duration_seconds": round(train_sec, 3),
                "predict_latency_ms": round(pred_ms, 2),
                "dataset_fingerprint": fingerprint,
            }
            art_path, meta_path = save_model_artifact(
                model_name=model_name,
                model_obj=model_obj,
                horizon_minutes=h_min,
                models_root=models_root,
                metadata=meta,
            )
            rec = {
                "experiment_id": f"exp_{exp_counter:03d}",
                "phase": "phase_3",
                "split": "val",
                "model": model_name,
                "horizon_minutes": h_min,
                "horizon_steps": h_steps,
                "status": status,
                "reason": reason,
                "train_seconds": round(train_sec, 3),
                "predict_ms": round(pred_ms, 2),
                **metrics,
                "hyperparameters": json.dumps(params, sort_keys=True),
                "artifact_path": str(art_path),
                "metadata_path": str(meta_path),
                "artifact_size_bytes": art_path.stat().st_size,
                "dataset_fingerprint": fingerprint,
                "random_seed": seed,
            }
            horizon_results.append(rec)
            fitted_models[model_name] = (model_obj, preds, rec)
            _append_experiment_log(log_path, rec)

        # 1. Persistence baseline.
        t0 = time.perf_counter()
        pers = PersistenceBaseline(last_speed_col_idx=0).fit(train_gbdt.X, train_gbdt.y_original)
        t_fit = time.perf_counter() - t0
        t1 = time.perf_counter()
        p_preds = pers.predict(val_data.X)
        t_pred_ms = (time.perf_counter() - t1) * 1000.0
        _record_and_save("persistence", pers, p_preds, {}, t_fit, t_pred_ms)
        pers_mae = fitted_models["persistence"][2]["mae"]
        pers_rmse = fitted_models["persistence"][2]["rmse"]

        # 2. Historical average baseline.
        t0 = time.perf_counter()
        ha = HistoricalAverageBaseline().fit(
            train_gbdt.sensor_indices, train_gbdt.time_of_week_slots, train_gbdt.y_original
        )
        t_fit = time.perf_counter() - t0
        t1 = time.perf_counter()
        ha_preds = ha.predict(val_data.sensor_indices, val_data.time_of_week_slots)
        t_pred_ms = (time.perf_counter() - t1) * 1000.0
        _record_and_save("historical_average", ha, ha_preds, {}, t_fit, t_pred_ms)

        # 3. Linear Regression.
        t0 = time.perf_counter()
        lr = LinearRegressionModel().fit(train_gbdt.X, train_gbdt.y_original)
        t_fit = time.perf_counter() - t0
        t1 = time.perf_counter()
        lr_preds = lr.predict(val_data.X)
        t_pred_ms = (time.perf_counter() - t1) * 1000.0
        _record_and_save("linear_regression", lr, lr_preds, {}, t_fit, t_pred_ms)

        # 4. Random Forest (tuned on validation with bounded subset).
        best_rf = None
        for params in m_cfg["models"]["random_forest"]["param_grid"][:max_trials]:
            try:
                t0 = time.perf_counter()
                rf = RandomForestModel(**params, n_jobs=n_jobs, random_state=seed).fit(
                    train_rf.X, train_rf.y_original
                )
                t_fit = time.perf_counter() - t0
                t1 = time.perf_counter()
                preds = rf.predict(val_data.X)
                t_pred_ms = (time.perf_counter() - t1) * 1000.0
                m = compute_masked_metrics(val_data.y_original, preds, val_data.y_observed_mask, min_speed_mape)
                if best_rf is None or m["mae"] < best_rf[0]:
                    best_rf = (m["mae"], rf, preds, params, t_fit, t_pred_ms)
            except Exception as exc:
                logger.exception("RandomForest trial failed (%s): %s", params, exc)
        if best_rf is not None:
            _record_and_save("random_forest", best_rf[1], best_rf[2], best_rf[3], best_rf[4], best_rf[5])

        # 5. XGBoost (early stopping on validation set).
        best_xgb = None
        es_rounds = int(m_cfg["models"]["xgboost"].get("early_stopping_rounds", 20))
        for params in m_cfg["models"]["xgboost"]["param_grid"][:max_trials]:
            try:
                t0 = time.perf_counter()
                xm = XGBoostModel(
                    **params, early_stopping_rounds=es_rounds, n_jobs=n_jobs, random_state=seed
                ).fit(train_gbdt.X, train_gbdt.y_original, val_data.X, val_data.y_original)
                t_fit = time.perf_counter() - t0
                t1 = time.perf_counter()
                preds = xm.predict(val_data.X)
                t_pred_ms = (time.perf_counter() - t1) * 1000.0
                m = compute_masked_metrics(val_data.y_original, preds, val_data.y_observed_mask, min_speed_mape)
                if best_xgb is None or m["mae"] < best_xgb[0]:
                    best_xgb = (m["mae"], xm, preds, params, t_fit, t_pred_ms)
            except Exception as exc:
                logger.exception("XGBoost trial failed (%s): %s", params, exc)
        if best_xgb is not None:
            _record_and_save("xgboost", best_xgb[1], best_xgb[2], best_xgb[3], best_xgb[4], best_xgb[5])

        # 6. HistGradientBoosting.
        best_hgb = None
        es_flag = bool(m_cfg["models"]["hist_gradient_boosting"].get("early_stopping", True))
        for params in m_cfg["models"]["hist_gradient_boosting"]["param_grid"][:max_trials]:
            try:
                t0 = time.perf_counter()
                hgb = HistGradientBoostingModel(
                    **params, early_stopping=es_flag, random_state=seed
                ).fit(train_gbdt.X, train_gbdt.y_original)
                t_fit = time.perf_counter() - t0
                t1 = time.perf_counter()
                preds = hgb.predict(val_data.X)
                t_pred_ms = (time.perf_counter() - t1) * 1000.0
                m = compute_masked_metrics(val_data.y_original, preds, val_data.y_observed_mask, min_speed_mape)
                if best_hgb is None or m["mae"] < best_hgb[0]:
                    best_hgb = (m["mae"], hgb, preds, params, t_fit, t_pred_ms)
            except Exception as exc:
                logger.exception("HistGradientBoosting trial failed (%s): %s", params, exc)
        if best_hgb is not None:
            _record_and_save("hist_gradient_boosting", best_hgb[1], best_hgb[2], best_hgb[3], best_hgb[4], best_hgb[5])

        # Attach improvement over persistence.
        for rec in horizon_results:
            imp = compute_improvement_over_persistence(
                rec["mae"], pers_mae, rec["rmse"], pers_rmse
            )
            rec.update(imp)
            all_val_records.append(rec)

        # Pick winner on validation MAE.
        winner_rec = min(horizon_results, key=lambda r: r["mae"])
        winner_name = winner_rec["model"]
        winner_obj, winner_preds, _ = fitted_models[winner_name]
        best_preds_by_horizon[h_min] = (val_data.y_original, winner_preds)
        residual_summary_by_horizon[h_min] = summarize_residuals(val_data.y_original, winner_preds)
        sensor_eval_by_horizon[h_min] = analyze_sensor_errors(
            val_data.y_original,
            winner_preds,
            val_data.sensor_indices,
            sensor_ids,
            sensor_missing_rates=sensor_missing_rates,
            min_observed_samples=min_sensor_samples,
        )

        # Grouped permutation importance on a fixed-seed validation subsample.
        rng = np.random.default_rng(seed)
        max_perm_rows = min(len(val_data.y_original), int(budget["max_val_timestamps_perm_importance"]) * len(sensor_ids))
        perm_idx = rng.choice(len(val_data.y_original), size=max_perm_rows, replace=False)
        if hasattr(winner_obj, "predict") and winner_name != "historical_average":
            perm_importance_by_horizon[h_min] = compute_grouped_permutation_importance(
                winner_obj,
                val_data.X[perm_idx],
                val_data.y_original[perm_idx],
                feature_groups=feature_groups,
                n_repeats=perm_repeats,
                random_seed=seed,
            )

        selected_models[str(h_min)] = {
            "horizon_minutes": h_min,
            "horizon_steps": h_steps,
            "winner_model": winner_name,
            "winner_val_mae": winner_rec["mae"],
            "winner_val_rmse": winner_rec["rmse"],
            "models": {
                r["model"]: {
                    "metadata_path": r["metadata_path"],
                    "artifact_path": r["artifact_path"],
                    "hyperparameters": json.loads(r["hyperparameters"]),
                    "val_mae": r["mae"],
                    "val_rmse": r["rmse"],
                }
                for r in horizon_results
            },
        }

    comparison_df = build_comparison_table(all_val_records)
    comparison_df.to_csv(reports_dir / "validation_comparison.csv", index=False)

    saved_plots = save_validation_plots(
        comparison_df=comparison_df,
        best_preds_by_horizon=best_preds_by_horizon,
        perm_importance_by_horizon=perm_importance_by_horizon,
        output_dir=reports_dir,
    )

    frozen_record = freeze_selected_configs(
        selected_models=selected_models,
        dataset_fingerprint=fingerprint,
        output_path=reports_dir / "frozen_configs.json",
    )

    runtime_sec = time.perf_counter() - t_global
    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    summary = {
        "dataset": dataset_name,
        "dataset_fingerprint": fingerprint,
        "horizon_steps_map": horizon_steps_map,
        "feature_names": feature_names,
        "excluded_rows": excluded_rows_report,
        "residual_summary_by_horizon": residual_summary_by_horizon,
        "sensor_evaluation_by_horizon": sensor_eval_by_horizon,
        "grouped_permutation_importance": perm_importance_by_horizon,
        "frozen_config_sha256": frozen_record["config_sha256"],
        "saved_plots": [str(p) for p in saved_plots],
        "runtime_seconds": round(runtime_sec, 2),
        "peak_memory_mb": round(peak_mem_bytes / (1024 * 1024), 2),
        "status": "STOPPED_AT_TEST_GATE",
    }
    (reports_dir / "validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_frozen_test_evaluation(
    config_path: str | Path | None = None,
    model_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run one-shot test evaluation for all frozen models and baselines."""
    cfg = load_config(config_path)
    m_cfg = load_model_training_config(model_config_path)
    paths = get_project_paths(cfg)
    models_root = paths["models_dir"]
    reports_dir = paths["reports_dir"]
    frozen_path = reports_dir / "frozen_configs.json"
    test_results_path = reports_dir / "test_results.json"

    frozen = check_test_gate_before_run(frozen_path, test_results_path)

    dataset_name = m_cfg["experiment"]["dataset"]
    p2 = load_phase2_artifacts(dataset_name, config=cfg)
    manifest = p2["manifest"]
    scaler = p2["scaler"]
    timestamps = p2["timestamps"]
    sampling_min = float(manifest["validation_summary"]["measured_interval_minutes"])
    p2_cfg = manifest["preprocessing_config"]
    feat_cfg = m_cfg["features"]
    lag_steps = [int(l) for l in feat_cfg["lag_steps"]]
    roll_mins = [int(w) for w in feat_cfg["rolling_window_minutes"]]
    min_speed_mape = float(m_cfg["evaluation"]["min_speed_for_mape"])

    s_mean, s_std = compute_train_sensor_stats(
        p2["splits"]["train"]["targets_raw"], p2["splits"]["train"]["observed_mask"]
    )
    test_info = manifest["splits"]["test"]
    test_ts = timestamps[test_info["start_index"] : test_info["end_index_exclusive"]]
    test_slice = p2["splits"]["test"]
    log_path = reports_dir / "experiment_log.csv"

    results: list[dict[str, Any]] = []
    for h_str, h_info in frozen["selected_models"].items():
        h_min = int(h_str)
        h_steps = int(h_info["horizon_steps"])
        test_data = build_tabular_split(
            split_features=test_slice["features"],
            split_targets_raw=test_slice["targets_raw"],
            split_observed_mask=test_slice["observed_mask"],
            split_timestamps_str=test_ts,
            scaler=scaler,
            horizon_steps=h_steps,
            lag_steps=lag_steps,
            rolling_window_minutes=roll_mins,
            sampling_interval_minutes=sampling_min,
            sensor_train_mean=s_mean,
            sensor_train_std=s_std,
            am_peak_hours=p2_cfg["timestamps"]["am_peak_hours"],
            pm_peak_hours=p2_cfg["timestamps"]["pm_peak_hours"],
            include_sensor_stats=bool(feat_cfg["include_sensor_stats"]),
            include_latest_observed_flag=bool(feat_cfg["include_latest_observed_flag"]),
            max_timestamps=None,
        )

        pers_mae = None
        pers_rmse = None
        h_records: list[dict[str, Any]] = []
        for model_name, m_entry in h_info["models"].items():
            obj, meta = load_model_artifact(m_entry["metadata_path"], models_root)
            t1 = time.perf_counter()
            if model_name == "historical_average":
                preds = obj.predict(test_data.sensor_indices, test_data.time_of_week_slots)
            elif model_name in ("random_forest", "hist_gradient_boosting"):
                X_in = test_data.X
                if model_name == "random_forest":
                    with np.errstate(all="ignore"):
                        med = np.nanmedian(X_in, axis=0)
                    X_in = np.where(np.isnan(X_in), med[None, :], X_in)
                preds = obj.predict(X_in).astype(np.float32)
            else:
                preds = obj.predict(test_data.X)
            pred_ms = (time.perf_counter() - t1) * 1000.0
            metrics = compute_masked_metrics(
                test_data.y_original, preds, test_data.y_observed_mask, min_speed_mape
            )
            if model_name == "persistence":
                pers_mae = metrics["mae"]
                pers_rmse = metrics["rmse"]
            rec = {
                "experiment_id": f"test_h{h_min}_{model_name}",
                "phase": "phase_3",
                "split": "test",
                "model": model_name,
                "horizon_minutes": h_min,
                "horizon_steps": h_steps,
                "status": "success",
                "reason": "",
                "train_seconds": meta.get("train_duration_seconds", 0.0),
                "predict_ms": round(pred_ms, 2),
                **metrics,
                "hyperparameters": json.dumps(m_entry["hyperparameters"], sort_keys=True),
                "dataset_fingerprint": frozen["dataset_fingerprint"],
                "random_seed": m_cfg["experiment"]["random_seed"],
            }
            h_records.append(rec)
            _append_experiment_log(log_path, rec)

        for rec in h_records:
            if pers_mae is not None and pers_rmse is not None:
                rec.update(
                    compute_improvement_over_persistence(
                        rec["mae"], pers_mae, rec["rmse"], pers_rmse
                    )
                )
            results.append(rec)

    payload = {
        "frozen_config_sha256": frozen["config_sha256"],
        "dataset_fingerprint": frozen["dataset_fingerprint"],
        "results": results,
    }
    test_results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    build_comparison_table(results).to_csv(reports_dir / "test_comparison.csv", index=False)
    return payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    out = run_validation_phase()
    print(json.dumps({
        "status": out["status"],
        "frozen_config_sha256": out["frozen_config_sha256"],
        "runtime_seconds": out["runtime_seconds"],
        "peak_memory_mb": out["peak_memory_mb"],
    }, indent=2))
