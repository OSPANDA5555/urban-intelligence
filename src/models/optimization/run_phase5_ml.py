"""Phase 5 ML optimization, bootstrap, error analysis, conformal, robustness & benchmark.

Strictly NEVER imports torch and NEVER touches the test split.
"""

from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml

from src.models.artifacts.model_registry import load_model_artifact, save_model_artifact
from src.models.baseline.histogram_gradient_boosting import HistGradientBoostingModel
from src.models.baseline.persistence import PersistenceBaseline
from src.models.baseline.xgboost_model import XGBoostModel
from src.models.benchmarking.benchmark import benchmark_callable, capture_environment_metadata
from src.models.evaluation.advanced_error_analysis import (
    compute_train_free_flow_speeds,
    run_advanced_error_analysis,
)
from src.models.evaluation.metrics import compute_masked_metrics
from src.models.evaluation.robustness import (
    array_sha256,
    corrupt_gaussian_noise,
    corrupt_missing_causal,
    corrupt_whole_sensor_outage,
    summarize_degradation,
)
from src.models.optimization.selection_rule import paired_block_bootstrap_mae_diff
from src.models.training.trainer import (
    build_tabular_split,
    compute_train_sensor_stats,
    get_feature_names_and_groups,
    load_phase2_artifacts,
)
from src.models.uncertainty.conformal import fit_and_evaluate_split_conformal
from src.utils.config import PROJECT_ROOT, get_project_paths, load_config
from src.utils.preprocessing_config import minutes_to_steps

logger = logging.getLogger(__name__)


def load_phase5_config() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs" / "phase5.yaml").read_text(encoding="utf-8"))


def run_phase5_ml() -> dict[str, Any]:
    cfg = load_config()
    p5_cfg = load_phase5_config()
    m3_cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "model_training.yaml").read_text(encoding="utf-8"))
    paths = get_project_paths(cfg)
    reports_dir = paths["phase5_reports_dir"]
    p5_models_dir = paths["phase5_models_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    p5_models_dir.mkdir(parents=True, exist_ok=True)

    ds_name = p5_cfg["experiment"]["dataset"]
    seed = int(p5_cfg["experiment"]["random_seed"])
    horizons = [int(h) for h in p5_cfg["experiment"]["horizons_minutes"]]

    p2 = load_phase2_artifacts(ds_name, config=cfg)
    manifest = p2["manifest"]
    scaler = p2["scaler"]
    sensor_ids = p2["sensor_ids"]
    timestamps = p2["timestamps"]
    fingerprint = p2["fingerprint"]

    # Record input array hashes to verify zero mutation after robustness tests.
    raw_val_feat_sha_before = array_sha256(p2["splits"]["val"]["features"])
    raw_val_tgt_sha_before = array_sha256(p2["splits"]["val"]["targets_raw"])

    sampling_min = float(manifest["validation_summary"]["measured_interval_minutes"])
    horizon_steps_map = {h: minutes_to_steps(h, sampling_min) for h in horizons}
    am_peak = manifest["preprocessing_config"]["timestamps"]["am_peak_hours"]
    pm_peak = manifest["preprocessing_config"]["timestamps"]["pm_peak_hours"]
    lag_steps = [int(l) for l in m3_cfg["features"]["lag_steps"]]
    roll_mins = [int(w) for w in m3_cfg["features"]["rolling_window_minutes"]]
    min_speed_mape = float(p5_cfg["benchmarking"]["min_speed_for_mape"])
    feature_names, _ = get_feature_names_and_groups(lag_steps, roll_mins, True, True)

    tr_s, va_s = p2["splits"]["train"], p2["splits"]["val"]
    tr_info, va_info = manifest["splits"]["train"], manifest["splits"]["val"]
    tr_ts = timestamps[tr_info["start_index"] : tr_info["end_index_exclusive"]]
    va_ts = timestamps[va_info["start_index"] : va_info["end_index_exclusive"]]
    s_mean, s_std = compute_train_sensor_stats(tr_s["targets_raw"], tr_s["observed_mask"])
    ff_speeds = compute_train_free_flow_speeds(
        tr_s["targets_raw"], tr_s["observed_mask"], float(p5_cfg["error_analysis"]["free_flow_quantile"])
    )

    opt_rows: list[dict[str, Any]] = []
    bootstrap_results: dict[str, Any] = {}
    error_analysis_results: dict[str, Any] = {}
    uncertainty_results: dict[str, Any] = {}
    robustness_results: dict[str, Any] = {}
    benchmark_rows: list[dict[str, Any]] = []
    selected_ml: dict[str, Any] = {}

    opt_cfg = p5_cfg["optimization"]
    n_jobs = int(opt_cfg["max_n_jobs"])

    for h_min in horizons:
        h_steps = horizon_steps_map[h_min]
        logger.info("=== Phase 5 ML Horizon %dm (%d steps) ===", h_min, h_steps)

        va_data = build_tabular_split(
            va_s["features"], va_s["targets_raw"], va_s["observed_mask"], va_ts,
            scaler, h_steps, lag_steps, roll_mins, sampling_min, s_mean, s_std,
            am_peak, pm_peak, True, True,
            max_timestamps=int(opt_cfg["max_val_timestamps"]),
        )
        tr_data = build_tabular_split(
            tr_s["features"], tr_s["targets_raw"], tr_s["observed_mask"], tr_ts,
            scaler, h_steps, lag_steps, roll_mins, sampling_min, s_mean, s_std,
            am_peak, pm_peak, True, True,
            max_timestamps=int(opt_cfg["max_train_timestamps_gbdt"]),
        )

        # Load Phase 3 reference XGBoost & Persistence for paired bootstrap.
        p3_xgb_meta = paths["models_dir"] / "xgboost" / f"xgboost_h{h_min}m_metadata.json"
        p3_xgb, _ = load_model_artifact(p3_xgb_meta, paths["models_dir"])
        p3_xgb_preds = p3_xgb.predict(va_data.X).astype(np.float32)
        p3_xgb_metrics = compute_masked_metrics(va_data.y_original, p3_xgb_preds, va_data.y_observed_mask, min_speed_mape)

        pers = PersistenceBaseline(0).fit(tr_data.X, tr_data.y_original)
        pers_preds = pers.predict(va_data.X)

        # Narrow XGBoost optimization (saved under models/phase5/ — never touches Phase 3!).
        best_xgb = None
        for idx, params in enumerate(opt_cfg["xgboost"]["param_grid"], start=1):
            t0 = time.perf_counter()
            xm = XGBoostModel(
                **params,
                early_stopping_rounds=int(opt_cfg["xgboost"]["early_stopping_rounds"]),
                n_jobs=n_jobs,
                random_state=seed,
            ).fit(tr_data.X, tr_data.y_original, va_data.X, va_data.y_original)
            dt = time.perf_counter() - t0
            preds = xm.predict(va_data.X)
            m = compute_masked_metrics(va_data.y_original, preds, va_data.y_observed_mask, min_speed_mape)
            opt_rows.append({
                "model": "xgboost_p5",
                "trial": idx,
                "horizon_min": h_min,
                "params": json.dumps(params, sort_keys=True),
                "train_seconds": round(dt, 2),
                "mae": m["mae"],
                "rmse": m["rmse"],
                "r2": m["r2"],
                "mape_pct": m["mape_pct"],
                "status": "success",
                "dataset_fingerprint": fingerprint,
            })
            if best_xgb is None or m["mae"] < best_xgb["metrics"]["mae"]:
                best_xgb = {"model": xm, "preds": preds, "params": params, "metrics": m, "train_seconds": dt}

        # Narrow HistGradientBoosting optimization.
        best_hgb = None
        for idx, params in enumerate(opt_cfg["hist_gradient_boosting"]["param_grid"], start=1):
            t0 = time.perf_counter()
            hgb = HistGradientBoostingModel(
                **params,
                early_stopping=bool(opt_cfg["hist_gradient_boosting"]["early_stopping"]),
                random_state=seed,
            ).fit(tr_data.X, tr_data.y_original)
            dt = time.perf_counter() - t0
            preds = hgb.predict(va_data.X)
            m = compute_masked_metrics(va_data.y_original, preds, va_data.y_observed_mask, min_speed_mape)
            opt_rows.append({
                "model": "hist_gradient_boosting_p5",
                "trial": idx,
                "horizon_min": h_min,
                "params": json.dumps(params, sort_keys=True),
                "train_seconds": round(dt, 2),
                "mae": m["mae"],
                "rmse": m["rmse"],
                "r2": m["r2"],
                "mape_pct": m["mape_pct"],
                "status": "success",
                "dataset_fingerprint": fingerprint,
            })
            if best_hgb is None or m["mae"] < best_hgb["metrics"]["mae"]:
                best_hgb = {"model": hgb, "preds": preds, "params": params, "metrics": m, "train_seconds": dt}

        assert best_xgb is not None and best_hgb is not None

        # Save new Phase 5 versioned artifacts.
        xgb_art, xgb_meta = save_model_artifact(
            "xgboost", best_xgb["model"], h_min, p5_models_dir,
            {
                "version": "phase5-opt-v1",
                "feature_names": feature_names,
                "hyperparameters": best_xgb["params"],
                "val_metrics": best_xgb["metrics"],
                "train_seconds": round(best_xgb["train_seconds"], 2),
                "dataset_fingerprint": fingerprint,
                "random_seed": seed,
            },
        )
        hgb_art, hgb_meta = save_model_artifact(
            "hist_gradient_boosting", best_hgb["model"], h_min, p5_models_dir,
            {
                "version": "phase5-opt-v1",
                "feature_names": feature_names,
                "hyperparameters": best_hgb["params"],
                "val_metrics": best_hgb["metrics"],
                "train_seconds": round(best_hgb["train_seconds"], 2),
                "dataset_fingerprint": fingerprint,
                "random_seed": seed,
            },
        )

        # Daily block IDs for paired block bootstrap.
        day_blocks = pd.to_datetime(va_data.timestamps).strftime("%Y-%m-%d").to_numpy()
        bs_cfg = p5_cfg["bootstrap"]
        bootstrap_results[str(h_min)] = {
            "xgboost_p5_vs_xgboost_p3": paired_block_bootstrap_mae_diff(
                va_data.y_original, best_xgb["preds"], p3_xgb_preds, day_blocks,
                int(bs_cfg["n_resamples"]), float(bs_cfg["confidence_level"]), seed,
            ),
            "xgboost_p5_vs_hgb_p5": paired_block_bootstrap_mae_diff(
                va_data.y_original, best_xgb["preds"], best_hgb["preds"], day_blocks,
                int(bs_cfg["n_resamples"]), float(bs_cfg["confidence_level"]), seed,
            ),
            "xgboost_p5_vs_persistence": paired_block_bootstrap_mae_diff(
                va_data.y_original, best_xgb["preds"], pers_preds, day_blocks,
                int(bs_cfg["n_resamples"]), float(bs_cfg["confidence_level"]), seed,
            ),
        }

        # Advanced error analysis (validation only) for xgboost_p5.
        ea_cfg = p5_cfg["error_analysis"]
        error_analysis_results[str(h_min)] = run_advanced_error_analysis(
            y_true=va_data.y_original,
            y_pred=best_xgb["preds"],
            last_observed_speed=va_data.X[:, 0],
            sensor_indices=va_data.sensor_indices,
            timestamps_str=va_data.timestamps,
            free_flow_speeds=ff_speeds,
            time_buckets=ea_cfg["time_buckets"],
            congestion_thresholds=ea_cfg["congestion_thresholds"],
            min_samples_per_slice=int(ea_cfg["min_samples_per_slice"]),
        )

        # Causal split conformal prediction intervals (first 50% val cal, last 50% val eval).
        u_cfg = p5_cfg["uncertainty"]
        mid = int(len(va_data.y_original) * float(u_cfg["calibration_fraction"]))
        uncertainty_results[str(h_min)] = fit_and_evaluate_split_conformal(
            va_data.y_original[:mid], best_xgb["preds"][:mid], va_data.y_observed_mask[:mid],
            va_data.y_original[mid:], best_xgb["preds"][mid:], va_data.y_observed_mask[mid:],
            nominal_levels=u_cfg["nominal_levels"],
        )

        # Robustness suite (input-only corruption on 400 validation timestamps) for 15m xgboost_p5.
        if h_min == 15:
            rob_cfg = p5_cfg["robustness"]
            n_t = int(rob_cfg["eval_max_timestamps"])
            r_feat = va_s["features"][:n_t].copy()
            r_tgt = va_s["targets_raw"][:n_t]
            r_obs = va_s["observed_mask"][:n_t]
            r_ts = va_ts[:n_t]
            speed_orig = scaler.inverse_transform(r_feat[:, :, 0]).astype(np.float32)

            clean_vd = build_tabular_split(
                r_feat, r_tgt, r_obs, r_ts, scaler, h_steps, lag_steps, roll_mins,
                sampling_min, s_mean, s_std, am_peak, pm_peak, True, True,
            )
            clean_mae = compute_masked_metrics(
                clean_vd.y_original, best_xgb["model"].predict(clean_vd.X), clean_vd.y_observed_mask
            )["mae"]

            def _eval_corrupted_speed(c_speed_orig: np.ndarray, c_obs: np.ndarray) -> float:
                c_feat = r_feat.copy()
                c_feat[:, :, 0] = scaler.transform(c_speed_orig).astype(np.float32)
                c_feat[:, :, 5] = c_obs.astype(np.float32)
                c_vd = build_tabular_split(
                    c_feat, r_tgt, r_obs, r_ts, scaler, h_steps, lag_steps, roll_mins,
                    sampling_min, s_mean, s_std, am_peak, pm_peak, True, True,
                )
                return compute_masked_metrics(
                    c_vd.y_original, best_xgb["model"].predict(c_vd.X), c_vd.y_observed_mask
                )["mae"]

            n_rep = int(rob_cfg["n_repeats"])
            for mf in rob_cfg["missing_fractions"]:
                maes = [
                    _eval_corrupted_speed(*corrupt_missing_causal(speed_orig, r_obs, float(mf), 6, seed + r))
                    for r in range(n_rep)
                ]
                robustness_results[f"missing_{int(mf*100)}pct"] = summarize_degradation(clean_mae, maes)

            for sf in rob_cfg["noise_sigmas_frac_of_sensor_std"]:
                maes = [
                    _eval_corrupted_speed(corrupt_gaussian_noise(speed_orig, r_obs, s_std, float(sf), seed + r), r_obs)
                    for r in range(n_rep)
                ]
                robustness_results[f"noise_{int(sf*100)}pct_std"] = summarize_degradation(clean_mae, maes)

            out_maes = [
                _eval_corrupted_speed(*corrupt_whole_sensor_outage(speed_orig, r_obs, int(rob_cfg["sensor_outage_steps"]), 20, seed + r))
                for r in range(n_rep)
            ]
            robustness_results["sensor_outage_6steps_20sensors"] = summarize_degradation(clean_mae, out_maes)

        selected_ml[str(h_min)] = {
            "xgboost_p5": {
                "metadata_path": str(xgb_meta),
                "artifact_path": str(xgb_art),
                "size_mb": round(xgb_art.stat().st_size / (1024 ** 2), 3),
                "params": best_xgb["params"],
                "val_metrics": best_xgb["metrics"],
                "train_seconds": round(best_xgb["train_seconds"], 2),
                "p3_xgb_val_mae": p3_xgb_metrics["mae"],
            },
            "hist_gradient_boosting_p5": {
                "metadata_path": str(hgb_meta),
                "artifact_path": str(hgb_art),
                "size_mb": round(hgb_art.stat().st_size / (1024 ** 2), 3),
                "params": best_hgb["params"],
                "val_metrics": best_hgb["metrics"],
                "train_seconds": round(best_hgb["train_seconds"], 2),
            },
        }

        # Benchmarking for h=15m (full-network 207 sensors + feature-building time).
        if h_min == 15:
            b_cfg = p5_cfg["benchmarking"]
            one_net_X = va_data.X[:207]
            feat_slice_f = va_s["features"][:40]
            feat_slice_t = va_s["targets_raw"][:40]
            feat_slice_o = va_s["observed_mask"][:40]
            feat_slice_ts = va_ts[:40]

            feat_bench = benchmark_callable(
                lambda: build_tabular_split(
                    feat_slice_f, feat_slice_t, feat_slice_o, feat_slice_ts,
                    scaler, h_steps, lag_steps, roll_mins, sampling_min, s_mean, s_std,
                    am_peak, pm_peak, True, True, max_timestamps=1,
                ),
                warmup_runs=int(b_cfg["warmup_runs"]),
                n_repetitions=int(b_cfg["n_repetitions"]),
            )
            for label, mdl, art_p, tr_s_val in [
                ("xgboost_p5", best_xgb["model"], xgb_art, best_xgb["train_seconds"]),
                ("hist_gradient_boosting_p5", best_hgb["model"], hgb_art, best_hgb["train_seconds"]),
            ]:
                mb = benchmark_callable(
                    lambda m=mdl: m.predict(one_net_X),
                    warmup_runs=int(b_cfg["warmup_runs"]),
                    n_repetitions=int(b_cfg["n_repetitions"]),
                )
                benchmark_rows.append({
                    "model": label,
                    "device": "cpu",
                    "feature_build_median_ms": feat_bench["median_ms"],
                    "model_only_median_ms": mb["median_ms"],
                    "full_network_median_ms": round(feat_bench["median_ms"] + mb["median_ms"], 3),
                    "full_network_p95_ms": round(feat_bench["p95_ms"] + mb["p95_ms"], 3),
                    "model_size_mb": round(art_p.stat().st_size / (1024 ** 2), 3),
                    "train_seconds": round(tr_s_val, 2),
                    "peak_rss_mb": mb["peak_rss_mb"],
                })

    # Verify original data arrays are untouched by SHA-256.
    assert array_sha256(p2["splits"]["val"]["features"]) == raw_val_feat_sha_before
    assert array_sha256(p2["splits"]["val"]["targets_raw"]) == raw_val_tgt_sha_before

    # Save optimization CSV.
    opt_csv = reports_dir / "optimization_results.csv"
    with opt_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(opt_rows[0].keys()))
        w.writeheader()
        w.writerows(opt_rows)

    env = capture_environment_metadata({"xgboost": xgb.__version__})
    ml_summary = {
        "dataset": ds_name,
        "dataset_fingerprint": fingerprint,
        "environment": env,
        "raw_data_integrity_verified": True,
        "selected_ml": selected_ml,
        "bootstrap": bootstrap_results,
        "error_analysis": error_analysis_results,
        "uncertainty_conformal": uncertainty_results,
        "robustness": robustness_results,
        "benchmark_ml": benchmark_rows,
    }
    (reports_dir / "ml_validation_summary.json").write_text(json.dumps(ml_summary, indent=2), encoding="utf-8")
    return ml_summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    out = run_phase5_ml()
    print("Phase 5 ML validation complete. Raw integrity verified:", out["raw_data_integrity_verified"])
