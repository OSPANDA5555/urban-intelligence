"""Phase 4 deep learning experiment runner: validation tuning, 3-seed runs, and gated test."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.data.graph_loader import (
    normalize_adjacency,
    safe_load_adjacency_pickle_once,
    validate_adjacency,
)
from src.data.torch_dataset import (
    TrafficTorchDataset,
    build_dataloader,
    select_device,
)
from src.features.sequence_generator import TrafficWindowDataset
from src.models.deep_learning.graph_temporal_model import GraphTemporalGRU
from src.models.deep_learning.gru_model import TrafficGRU
from src.models.deep_learning.lstm_model import TrafficLSTM
from src.models.evaluation.deep_learning_metrics import evaluate_multi_horizon_metrics
from src.models.evaluation.metrics import compute_improvement_over_persistence
from src.models.evaluation.test_gate import (
    check_test_gate_before_run,
    freeze_selected_configs,
)
from src.models.evaluation.training_visualization import (
    save_dl_comparison_plot,
    save_loss_curves,
)
from src.models.training.checkpoint_manager import load_checkpoint, save_checkpoint
from src.models.training.deep_learning_trainer import (
    count_parameters,
    predict_all,
    set_global_seed,
    train_model,
)
from src.models.training.experiment_tracker import append_dl_experiment
from src.models.training.trainer import load_phase2_artifacts
from src.utils.config import PROJECT_ROOT, get_project_paths, load_config
from src.utils.preprocessing_config import minutes_to_steps

logger = logging.getLogger(__name__)

DEFAULT_DL_CONFIG_PATH = PROJECT_ROOT / "configs" / "deep_learning.yaml"


def load_dl_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path is not None else DEFAULT_DL_CONFIG_PATH
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Deep learning config not found: {cfg_path}")
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def _build_model(
    model_name: str,
    params: dict[str, Any],
    input_size: int,
    n_sensors: int,
    horizon_steps: int,
    adj_norm: np.ndarray | None = None,
    use_sensor_embedding: bool = False,
    embedding_dim: int = 8,
):
    if model_name == "lstm":
        return TrafficLSTM(
            input_size=input_size,
            n_sensors=n_sensors,
            horizon_steps=horizon_steps,
            hidden_size=int(params["hidden_size"]),
            num_layers=int(params["num_layers"]),
            dropout=float(params["dropout"]),
            use_sensor_embedding=use_sensor_embedding,
            embedding_dim=embedding_dim,
        )
    if model_name == "gru":
        return TrafficGRU(
            input_size=input_size,
            n_sensors=n_sensors,
            horizon_steps=horizon_steps,
            hidden_size=int(params["hidden_size"]),
            num_layers=int(params["num_layers"]),
            dropout=float(params["dropout"]),
            use_sensor_embedding=use_sensor_embedding,
            embedding_dim=embedding_dim,
        )
    if model_name == "graph_temporal":
        if adj_norm is None:
            raise ValueError("adj_norm is required for graph_temporal model.")
        return GraphTemporalGRU(
            adj_normalized=adj_norm,
            input_size=input_size,
            horizon_steps=horizon_steps,
            hidden_size=int(params["hidden_size"]),
            num_layers=int(params["num_layers"]),
            dropout=float(params["dropout"]),
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def run_dl_validation_phase(
    config_path: str | Path | None = None,
    dl_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run hyperparameter tuning + 3-seed validation runs and STOP at Test-Set Gate."""
    t_global = time.perf_counter()
    cfg = load_config(config_path)
    dl_cfg = load_dl_config(dl_config_path)
    paths = get_project_paths(cfg)
    dl_models_root = paths["dl_models_dir"]
    reports_dir = paths["phase4_reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    log_path = reports_dir / "experiment_log.csv"

    ds_name = dl_cfg["experiment"]["dataset"]
    base_seed = int(dl_cfg["experiment"]["random_seed"])
    final_seeds = [int(s) for s in dl_cfg["experiment"]["final_seeds"]]

    p2 = load_phase2_artifacts(ds_name, config=cfg)
    manifest = p2["manifest"]
    scaler = p2["scaler"]
    sensor_ids = p2["sensor_ids"]
    timestamps = p2["timestamps"]
    fingerprint = p2["fingerprint"]

    sampling_min = float(manifest["validation_summary"]["measured_interval_minutes"])
    horizons_min = [int(h) for h in dl_cfg["data"]["horizons_minutes"]]
    horizon_map = {h: minutes_to_steps(h, sampling_min) for h in horizons_min}
    max_horizon = max(horizon_map.values())
    input_steps = int(dl_cfg["data"]["input_steps"])
    input_size = len(manifest["feature_names"])
    n_sensors = len(sensor_ids)
    nan_fill = float(dl_cfg["data"]["nan_fill_value"])
    num_workers = int(dl_cfg["data"]["num_workers"])
    train_stride = int(dl_cfg["data"]["train_window_stride"])
    val_stride = int(dl_cfg["data"]["val_window_stride"])
    min_speed_mape = float(dl_cfg["evaluation"]["min_speed_for_mape"])

    # Load validated adjacency strictly from .npz (restricted unpickler only runs if .npz missing).
    pkl_path = paths["sensor_graph_dir"] / "adj_mx.pkl"
    npz_path = paths["sensor_graph_dir"] / "adj_mx.npz"
    adj_norm = None
    adj_report: dict[str, Any] = {"loaded": False}
    try:
        adj_data = safe_load_adjacency_pickle_once(pkl_path, npz_path)
        adj_report = validate_adjacency(adj_data["adj_mx"], adj_data["sensor_ids"], sensor_ids)
        adj_norm = normalize_adjacency(
            adj_data["adj_mx"],
            method=dl_cfg["models"]["graph_temporal"]["adj_normalization"],
            add_self_loops=bool(dl_cfg["models"]["graph_temporal"]["add_self_loops"]),
        )
        adj_report["npz_sha256"] = adj_data["npz_sha256"]
    except Exception as exc:
        logger.error("Adjacency loading failed; skipping graph_temporal: %s", exc)
        adj_report = {"loaded": False, "error": str(exc)}

    tr_s, va_s = p2["splits"]["train"], p2["splits"]["val"]
    tr_info, va_info = manifest["splits"]["train"], manifest["splits"]["val"]

    tr_win = TrafficWindowDataset(
        tr_s["features"],
        tr_s["targets_raw"],
        tr_s["observed_mask"],
        timestamps[tr_info["start_index"] : tr_info["end_index_exclusive"]],
        sensor_ids,
        input_steps,
        max_horizon,
    )
    va_win = TrafficWindowDataset(
        va_s["features"],
        va_s["targets_raw"],
        va_s["observed_mask"],
        timestamps[va_info["start_index"] : va_info["end_index_exclusive"]],
        sensor_ids,
        input_steps,
        max_horizon,
    )
    tr_ds = TrafficTorchDataset(
        tr_win, scaler.params["mean"], scaler.params["std"], nan_fill, stride=train_stride
    )
    va_ds = TrafficTorchDataset(
        va_win, scaler.params["mean"], scaler.params["std"], nan_fill, stride=val_stride
    )

    device = select_device()
    tr_cfg = dl_cfg["training"]
    loss_name = tr_cfg["loss"]
    huber_delta = float(tr_cfg["huber_delta"])
    grad_clip = float(tr_cfg["grad_clip_norm"])
    sched_pat = int(tr_cfg["scheduler_patience"])
    sched_fac = float(tr_cfg["scheduler_factor"])
    es_pat = int(tr_cfg["early_stopping_patience"])
    max_epochs = int(tr_cfg["max_epochs"])
    max_minutes = float(tr_cfg["max_minutes_per_run"])
    max_trials = int(tr_cfg["max_trials_per_model"])

    model_names = ["lstm", "gru"]
    if adj_norm is not None:
        model_names.append("graph_temporal")

    tuning_results: dict[str, list[dict[str, Any]]] = {}
    selected_configs: dict[str, dict[str, Any]] = {}
    seed_summaries: dict[str, dict[str, Any]] = {}
    best_histories: dict[str, dict[str, list[float]]] = {}
    exp_counter = 0

    for model_name in model_names:
        m_cfg = dl_cfg["models"][model_name]
        grid = m_cfg["param_grid"][:max_trials]
        use_emb = bool(m_cfg.get("use_sensor_embedding", False))
        emb_dim = int(m_cfg.get("embedding_dim", 8))

        logger.info("=== Tuning %s (%d trials) on %s ===", model_name, len(grid), device)
        tuning_results[model_name] = []
        best_trial: dict[str, Any] | None = None

        for trial_idx, params in enumerate(grid, start=1):
            exp_counter += 1
            exp_id = f"dl_tune_{model_name}_{trial_idx:02d}"
            try:
                set_global_seed(base_seed)
                tr_loader = build_dataloader(
                    tr_ds, batch_size=int(params["batch_size"]), shuffle=True, seed=base_seed, num_workers=num_workers
                )
                va_loader = build_dataloader(
                    va_ds, batch_size=int(params["batch_size"]), shuffle=False, seed=base_seed, num_workers=num_workers
                )
                model = _build_model(
                    model_name, params, input_size, n_sensors, max_horizon, adj_norm, use_emb, emb_dim
                )
                n_params = count_parameters(model)
                res = train_model(
                    model,
                    tr_loader,
                    va_loader,
                    device,
                    lr=float(params["lr"]),
                    max_epochs=max_epochs,
                    loss_name=loss_name,
                    huber_delta=huber_delta,
                    grad_clip_norm=grad_clip,
                    scheduler_patience=sched_pat,
                    scheduler_factor=sched_fac,
                    early_stopping_patience=es_pat,
                    max_minutes=max_minutes,
                )
                preds_s, tgts_s, masks_s, pred_ms = predict_all(model, va_loader, device)
                mh = evaluate_multi_horizon_metrics(preds_s, tgts_s, masks_s, scaler, horizon_map, min_speed_mape)
                mean_mae = float(np.mean([mh[str(h)]["mae"] for h in horizons_min]))

                row = {
                    "experiment_id": exp_id,
                    "model": model_name,
                    "split": "val",
                    "dataset_fingerprint": fingerprint,
                    "input_steps": input_steps,
                    "horizon_steps": max_horizon,
                    "hyperparameters": json.dumps(params, sort_keys=True),
                    "seed": base_seed,
                    "device": str(device),
                    "status": res["status"],
                    "reason": res["reason"],
                    "train_seconds": res["train_seconds"],
                    "epochs_run": res["epochs_run"],
                    "best_epoch": res["best_epoch"],
                    "best_val_loss": res["best_val_loss"],
                    "param_count": n_params,
                    "predict_ms": round(pred_ms, 2),
                    "mae_15m": mh["15"]["mae"],
                    "rmse_15m": mh["15"]["rmse"],
                    "r2_15m": mh["15"]["r2"],
                    "mae_30m": mh["30"]["mae"],
                    "rmse_30m": mh["30"]["rmse"],
                    "r2_30m": mh["30"]["r2"],
                    "mae_60m": mh["60"]["mae"],
                    "rmse_60m": mh["60"]["rmse"],
                    "r2_60m": mh["60"]["r2"],
                }
                append_dl_experiment(log_path, row)
                tuning_results[model_name].append(row)

                if res["status"] == "success" and (best_trial is None or mean_mae < best_trial["mean_mae"]):
                    best_trial = {"mean_mae": mean_mae, "params": params, "param_count": n_params}
            except Exception as exc:
                logger.exception("Trial %s failed: %s", exp_id, exc)
                append_dl_experiment(
                    log_path,
                    {
                        "experiment_id": exp_id,
                        "model": model_name,
                        "split": "val",
                        "dataset_fingerprint": fingerprint,
                        "input_steps": input_steps,
                        "horizon_steps": max_horizon,
                        "hyperparameters": json.dumps(params, sort_keys=True),
                        "seed": base_seed,
                        "device": str(device),
                        "status": "failed",
                        "reason": str(exc),
                    },
                )

        if best_trial is None:
            logger.error("No successful trials for %s", model_name)
            continue

        # Re-run winning configuration across multiple seeds (mean ± std).
        best_params = best_trial["params"]
        logger.info("=== Re-running %s winner across seeds %s: %s ===", model_name, final_seeds, best_params)
        seed_runs: list[dict[str, Any]] = []
        best_seed_run: dict[str, Any] | None = None

        for seed in final_seeds:
            exp_counter += 1
            run_id = f"{model_name}_best_seed{seed}"
            set_global_seed(seed)
            tr_loader = build_dataloader(
                tr_ds, batch_size=int(best_params["batch_size"]), shuffle=True, seed=seed, num_workers=num_workers
            )
            va_loader = build_dataloader(
                va_ds, batch_size=int(best_params["batch_size"]), shuffle=False, seed=seed, num_workers=num_workers
            )
            model = _build_model(
                model_name, best_params, input_size, n_sensors, max_horizon, adj_norm, use_emb, emb_dim
            )
            n_params = count_parameters(model)
            res = train_model(
                model,
                tr_loader,
                va_loader,
                device,
                lr=float(best_params["lr"]),
                max_epochs=max_epochs,
                loss_name=loss_name,
                huber_delta=huber_delta,
                grad_clip_norm=grad_clip,
                scheduler_patience=sched_pat,
                scheduler_factor=sched_fac,
                early_stopping_patience=es_pat,
                max_minutes=max_minutes,
            )
            preds_s, tgts_s, masks_s, pred_ms = predict_all(model, va_loader, device)
            mh = evaluate_multi_horizon_metrics(preds_s, tgts_s, masks_s, scaler, horizon_map, min_speed_mape)
            ckpt_path, meta_path = save_checkpoint(
                model_name=model_name,
                run_id=run_id,
                model=model,
                dl_models_root=dl_models_root,
                metadata={
                    "dataset_fingerprint": fingerprint,
                    "input_steps": input_steps,
                    "horizon_map": horizon_map,
                    "hyperparameters": best_params,
                    "use_sensor_embedding": use_emb,
                    "embedding_dim": emb_dim,
                    "seed": seed,
                    "device": str(device),
                    "param_count": n_params,
                    "val_metrics": mh,
                    "train_seconds": res["train_seconds"],
                    "epochs_run": res["epochs_run"],
                    "best_epoch": res["best_epoch"],
                    "best_val_loss": res["best_val_loss"],
                },
            )
            row = {
                "experiment_id": run_id,
                "model": model_name,
                "split": "val",
                "dataset_fingerprint": fingerprint,
                "input_steps": input_steps,
                "horizon_steps": max_horizon,
                "hyperparameters": json.dumps(best_params, sort_keys=True),
                "seed": seed,
                "device": str(device),
                "status": res["status"],
                "reason": res["reason"],
                "train_seconds": res["train_seconds"],
                "epochs_run": res["epochs_run"],
                "best_epoch": res["best_epoch"],
                "best_val_loss": res["best_val_loss"],
                "param_count": n_params,
                "predict_ms": round(pred_ms, 2),
                "mae_15m": mh["15"]["mae"],
                "rmse_15m": mh["15"]["rmse"],
                "r2_15m": mh["15"]["r2"],
                "mae_30m": mh["30"]["mae"],
                "rmse_30m": mh["30"]["rmse"],
                "r2_30m": mh["30"]["r2"],
                "mae_60m": mh["60"]["mae"],
                "rmse_60m": mh["60"]["rmse"],
                "r2_60m": mh["60"]["r2"],
                "metadata_path": str(meta_path),
                "checkpoint_path": str(ckpt_path),
                "history": res["history"],
                "metrics_full": mh,
            }
            append_dl_experiment(log_path, row)
            seed_runs.append(row)
            if best_seed_run is None or res["best_val_loss"] < best_seed_run["best_val_loss"]:
                best_seed_run = row

        assert best_seed_run is not None
        best_histories[model_name] = best_seed_run["history"]
        seed_summaries[model_name] = {
            "params": best_params,
            "param_count": best_seed_run["param_count"],
            "n_seeds": len(final_seeds),
            "seeds": final_seeds,
            "best_seed": best_seed_run["seed"],
            "best_metadata_path": best_seed_run["metadata_path"],
            "best_checkpoint_path": best_seed_run["checkpoint_path"],
            "mean_train_seconds": round(float(np.mean([r["train_seconds"] for r in seed_runs])), 2),
            "mean_predict_ms": round(float(np.mean([r["predict_ms"] for r in seed_runs])), 2),
            "horizons": {
                str(h): {
                    "mae_mean": round(float(np.mean([r[f"mae_{h}m"] for r in seed_runs])), 4),
                    "mae_std": round(float(np.std([r[f"mae_{h}m"] for r in seed_runs])), 4),
                    "rmse_mean": round(float(np.mean([r[f"rmse_{h}m"] for r in seed_runs])), 4),
                    "rmse_std": round(float(np.std([r[f"rmse_{h}m"] for r in seed_runs])), 4),
                    "r2_mean": round(float(np.mean([r[f"r2_{h}m"] for r in seed_runs])), 4),
                    "r2_std": round(float(np.std([r[f"r2_{h}m"] for r in seed_runs])), 4),
                }
                for h in horizons_min
            },
        }
        selected_configs[model_name] = {
            "model_name": model_name,
            "hyperparameters": best_params,
            "use_sensor_embedding": use_emb,
            "embedding_dim": emb_dim,
            "best_seed": best_seed_run["seed"],
            "metadata_path": best_seed_run["metadata_path"],
            "checkpoint_path": best_seed_run["checkpoint_path"],
            "param_count": best_seed_run["param_count"],
            "val_mae_15m_mean": seed_summaries[model_name]["horizons"]["15"]["mae_mean"],
            "val_mae_30m_mean": seed_summaries[model_name]["horizons"]["30"]["mae_mean"],
            "val_mae_60m_mean": seed_summaries[model_name]["horizons"]["60"]["mae_mean"],
        }

    # Build comparison plot rows including Phase 3 validation references.
    comp_rows = [
        {
            "model": name,
            "mae_15m": info["horizons"]["15"]["mae_mean"],
            "mae_30m": info["horizons"]["30"]["mae_mean"],
            "mae_60m": info["horizons"]["60"]["mae_mean"],
        }
        for name, info in seed_summaries.items()
    ]
    p3_val_path = paths["reports_dir"] / "validation_comparison.csv"
    if p3_val_path.is_file():
        p3_df = pd.read_csv(p3_val_path)
        for ref_model in ("persistence", "historical_average", "xgboost"):
            sub = p3_df[p3_df["model"] == ref_model].set_index("horizon_minutes")
            if {15, 30, 60}.issubset(set(sub.index)):
                comp_rows.append(
                    {
                        "model": f"p3_{ref_model}",
                        "mae_15m": float(sub.loc[15, "mae"]),
                        "mae_30m": float(sub.loc[30, "mae"]),
                        "mae_60m": float(sub.loc[60, "mae"]),
                    }
                )

    loss_plot = save_loss_curves(best_histories, reports_dir / "val_loss_curves.png")
    comp_plot = save_dl_comparison_plot(comp_rows, reports_dir / "val_dl_vs_p3_comparison.png")

    frozen_record = freeze_selected_configs(
        selected_models=selected_configs,
        dataset_fingerprint=fingerprint,
        output_path=reports_dir / "frozen_configs.json",
    )

    summary = {
        "dataset": ds_name,
        "dataset_fingerprint": fingerprint,
        "device": str(device),
        "input_steps": input_steps,
        "horizon_map": horizon_map,
        "adjacency_validation": adj_report,
        "seed_summaries": seed_summaries,
        "comparison_rows": comp_rows,
        "frozen_config_sha256": frozen_record["config_sha256"],
        "plots": [str(loss_plot), str(comp_plot)],
        "runtime_seconds": round(time.perf_counter() - t_global, 2),
        "status": "STOPPED_AT_TEST_GATE",
    }
    (reports_dir / "validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def run_frozen_dl_test_evaluation(
    config_path: str | Path | None = None,
    dl_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """One-shot test evaluation for frozen Phase 4 DL checkpoints."""
    cfg = load_config(config_path)
    dl_cfg = load_dl_config(dl_config_path)
    paths = get_project_paths(cfg)
    dl_models_root = paths["dl_models_dir"]
    reports_dir = paths["phase4_reports_dir"]
    frozen_path = reports_dir / "frozen_configs.json"
    test_results_path = reports_dir / "test_results.json"

    frozen = check_test_gate_before_run(frozen_path, test_results_path)

    ds_name = dl_cfg["experiment"]["dataset"]
    p2 = load_phase2_artifacts(ds_name, config=cfg)
    manifest = p2["manifest"]
    scaler = p2["scaler"]
    sensor_ids = p2["sensor_ids"]
    timestamps = p2["timestamps"]

    sampling_min = float(manifest["validation_summary"]["measured_interval_minutes"])
    horizons_min = [int(h) for h in dl_cfg["data"]["horizons_minutes"]]
    horizon_map = {h: minutes_to_steps(h, sampling_min) for h in horizons_min}
    max_horizon = max(horizon_map.values())
    input_steps = int(dl_cfg["data"]["input_steps"])
    input_size = len(manifest["feature_names"])
    n_sensors = len(sensor_ids)
    nan_fill = float(dl_cfg["data"]["nan_fill_value"])
    min_speed_mape = float(dl_cfg["evaluation"]["min_speed_for_mape"])

    # Load adjacency strictly from .npz cache (no pickle touched).
    npz_path = paths["sensor_graph_dir"] / "adj_mx.npz"
    adj_norm = None
    if npz_path.is_file():
        adj_data = safe_load_adjacency_pickle_once(
            paths["sensor_graph_dir"] / "adj_mx.pkl", npz_path
        )
        adj_norm = normalize_adjacency(
            adj_data["adj_mx"],
            method=dl_cfg["models"]["graph_temporal"]["adj_normalization"],
            add_self_loops=bool(dl_cfg["models"]["graph_temporal"]["add_self_loops"]),
        )

    te_s = p2["splits"]["test"]
    te_info = manifest["splits"]["test"]
    te_win = TrafficWindowDataset(
        te_s["features"],
        te_s["targets_raw"],
        te_s["observed_mask"],
        timestamps[te_info["start_index"] : te_info["end_index_exclusive"]],
        sensor_ids,
        input_steps,
        max_horizon,
    )
    te_ds = TrafficTorchDataset(te_win, scaler.params["mean"], scaler.params["std"], nan_fill, stride=1)
    te_loader = build_dataloader(te_ds, batch_size=64, shuffle=False, seed=42, num_workers=0)
    device = select_device()

    # Load Phase 3 test persistence MAE for exact comparison note.
    p3_test_path = paths["reports_dir"] / "test_comparison.csv"
    pers_mae_map: dict[int, float] = {}
    pers_rmse_map: dict[int, float] = {}
    if p3_test_path.is_file():
        p3_df = pd.read_csv(p3_test_path)
        sub = p3_df[p3_df["model"] == "persistence"].set_index("horizon_minutes")
        for h in horizons_min:
            if h in sub.index:
                pers_mae_map[h] = float(sub.loc[h, "mae"])
                pers_rmse_map[h] = float(sub.loc[h, "rmse"])

    results: dict[str, Any] = {}
    log_path = reports_dir / "experiment_log.csv"

    for model_name, m_entry in frozen["selected_models"].items():
        model = _build_model(
            model_name,
            m_entry["hyperparameters"],
            input_size,
            n_sensors,
            max_horizon,
            adj_norm,
            bool(m_entry.get("use_sensor_embedding", False)),
            int(m_entry.get("embedding_dim", 8)),
        )
        load_checkpoint(m_entry["metadata_path"], model, dl_models_root, map_location="cpu")
        model = model.to(device)
        preds_s, tgts_s, masks_s, pred_ms = predict_all(model, te_loader, device)
        mh = evaluate_multi_horizon_metrics(preds_s, tgts_s, masks_s, scaler, horizon_map, min_speed_mape)

        for h in horizons_min:
            if h in pers_mae_map:
                mh[str(h)].update(
                    compute_improvement_over_persistence(
                        mh[str(h)]["mae"], pers_mae_map[h], mh[str(h)]["rmse"], pers_rmse_map[h]
                    )
                )

        results[model_name] = {
            "seed": m_entry["best_seed"],
            "param_count": m_entry["param_count"],
            "predict_ms": round(pred_ms, 2),
            "horizons": mh,
        }
        append_dl_experiment(
            log_path,
            {
                "experiment_id": f"dl_test_{model_name}",
                "model": model_name,
                "split": "test",
                "dataset_fingerprint": frozen["dataset_fingerprint"],
                "input_steps": input_steps,
                "horizon_steps": max_horizon,
                "hyperparameters": json.dumps(m_entry["hyperparameters"], sort_keys=True),
                "seed": m_entry["best_seed"],
                "device": str(device),
                "status": "success",
                "reason": "",
                "param_count": m_entry["param_count"],
                "predict_ms": round(pred_ms, 2),
                "mae_15m": mh["15"]["mae"],
                "rmse_15m": mh["15"]["rmse"],
                "r2_15m": mh["15"]["r2"],
                "mae_30m": mh["30"]["mae"],
                "rmse_30m": mh["30"]["rmse"],
                "r2_30m": mh["30"]["r2"],
                "mae_60m": mh["60"]["mae"],
                "rmse_60m": mh["60"]["rmse"],
                "r2_60m": mh["60"]["r2"],
            },
        )

    payload = {
        "frozen_config_sha256": frozen["config_sha256"],
        "dataset_fingerprint": frozen["dataset_fingerprint"],
        "device": str(device),
        "n_test_windows": len(te_ds),
        "results": results,
    }
    test_results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    out = run_dl_validation_phase()
    print(
        json.dumps(
            {
                "status": out["status"],
                "device": out["device"],
                "frozen_config_sha256": out["frozen_config_sha256"],
                "runtime_seconds": out["runtime_seconds"],
            },
            indent=2,
        )
    )
