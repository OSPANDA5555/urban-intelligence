"""Phase 5 narrow DL refinement (GraphTemporalGRU) & benchmark (no xgboost import)."""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import torch
import yaml

from src.data.graph_loader import load_adjacency_npz, normalize_adjacency
from src.data.torch_dataset import TrafficTorchDataset, build_dataloader, select_device
from src.features.sequence_generator import TrafficWindowDataset
from src.models.benchmarking.benchmark import benchmark_callable, capture_environment_metadata
from src.models.deep_learning.graph_temporal_model import GraphTemporalGRU
from src.models.evaluation.deep_learning_metrics import evaluate_multi_horizon_metrics
from src.models.training.checkpoint_manager import save_checkpoint
from src.models.training.deep_learning_trainer import (
    count_parameters,
    predict_all,
    set_global_seed,
    train_model,
)
from src.models.training.trainer import load_phase2_artifacts
from src.utils.config import PROJECT_ROOT, get_project_paths, load_config
from src.utils.preprocessing_config import minutes_to_steps

logger = logging.getLogger(__name__)


def run_phase5_dl() -> dict[str, Any]:
    cfg = load_config()
    p5_cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "phase5.yaml").read_text(encoding="utf-8"))
    paths = get_project_paths(cfg)
    reports_dir = paths["phase5_reports_dir"]
    p5_models_dir = paths["phase5_models_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    p5_models_dir.mkdir(parents=True, exist_ok=True)

    ds_name = p5_cfg["experiment"]["dataset"]
    seeds = [int(s) for s in p5_cfg["experiment"]["final_seeds"]]
    horizons = [int(h) for h in p5_cfg["experiment"]["horizons_minutes"]]

    p2 = load_phase2_artifacts(ds_name, config=cfg)
    manifest = p2["manifest"]
    scaler = p2["scaler"]
    sensor_ids = p2["sensor_ids"]
    timestamps = p2["timestamps"]
    sampling_min = float(manifest["validation_summary"]["measured_interval_minutes"])
    horizon_map = {h: minutes_to_steps(h, sampling_min) for h in horizons}
    max_h = max(horizon_map.values())

    adj_data = load_adjacency_npz(paths["sensor_graph_dir"] / "adj_mx.npz")
    adj_norm = normalize_adjacency(adj_data["adj_mx"], method="random_walk", add_self_loops=True)

    g_cfg = p5_cfg["optimization"]["graph_temporal"]
    tr_s, va_s = p2["splits"]["train"], p2["splits"]["val"]
    tr_info, va_info = manifest["splits"]["train"], manifest["splits"]["val"]
    tr_win = TrafficWindowDataset(tr_s["features"], tr_s["targets_raw"], tr_s["observed_mask"], timestamps[: tr_info["end_index_exclusive"]], sensor_ids, 12, max_h)
    va_win = TrafficWindowDataset(va_s["features"], va_s["targets_raw"], va_s["observed_mask"], timestamps[va_info["start_index"] : va_info["end_index_exclusive"]], sensor_ids, 12, max_h)
    tr_ds = TrafficTorchDataset(tr_win, scaler.params["mean"], scaler.params["std"], stride=int(g_cfg["train_window_stride"]))
    va_ds = TrafficTorchDataset(va_win, scaler.params["mean"], scaler.params["std"], stride=int(g_cfg["val_window_stride"]))

    device = select_device()
    trials: list[dict[str, Any]] = []
    best_params = None
    best_mae = float("inf")

    for idx, params in enumerate(g_cfg["param_grid"], start=1):
        set_global_seed(seeds[0])
        tr_loader = build_dataloader(tr_ds, int(params["batch_size"]), shuffle=True, seed=seeds[0], num_workers=0)
        va_loader = build_dataloader(va_ds, int(params["batch_size"]), shuffle=False, seed=seeds[0], num_workers=0)
        model = GraphTemporalGRU(adj_norm, 6, max_h, int(params["hidden_size"]), int(params["num_layers"]), float(params["dropout"]))
        res = train_model(
            model, tr_loader, va_loader, device,
            lr=float(params["lr"]),
            max_epochs=int(g_cfg["max_epochs"]),
            early_stopping_patience=int(g_cfg["early_stopping_patience"]),
        )
        preds_s, tgts_s, masks_s, _ = predict_all(model, va_loader, device)
        mh = evaluate_multi_horizon_metrics(preds_s, tgts_s, masks_s, scaler, horizon_map, 5.0)
        mean_mae = float(np.mean([mh[str(h)]["mae"] for h in horizons]))
        trials.append({"trial": idx, "params": params, "train_seconds": res["train_seconds"], "val_metrics": mh, "mean_mae": round(mean_mae, 4)})
        if mean_mae < best_mae:
            best_mae = mean_mae
            best_params = params

    assert best_params is not None
    seed_runs: list[dict[str, Any]] = []
    best_run = None
    for seed in seeds:
        set_global_seed(seed)
        tr_loader = build_dataloader(tr_ds, int(best_params["batch_size"]), shuffle=True, seed=seed, num_workers=0)
        va_loader = build_dataloader(va_ds, int(best_params["batch_size"]), shuffle=False, seed=seed, num_workers=0)
        model = GraphTemporalGRU(adj_norm, 6, max_h, int(best_params["hidden_size"]), int(best_params["num_layers"]), float(best_params["dropout"]))
        res = train_model(
            model, tr_loader, va_loader, device,
            lr=float(best_params["lr"]),
            max_epochs=int(g_cfg["max_epochs"]),
            early_stopping_patience=int(g_cfg["early_stopping_patience"]),
        )
        preds_s, tgts_s, masks_s, _ = predict_all(model, va_loader, device)
        mh = evaluate_multi_horizon_metrics(preds_s, tgts_s, masks_s, scaler, horizon_map, 5.0)
        ckpt_p, meta_p = save_checkpoint(
            "graph_temporal_p5", f"graph_temporal_p5_seed{seed}", model, p5_models_dir,
            {
                "version": "phase5-opt-v1",
                "seed": seed,
                "hyperparameters": best_params,
                "val_metrics": mh,
                "param_count": count_parameters(model),
                "dataset_fingerprint": p2["fingerprint"],
            },
        )
        run_info = {
            "seed": seed,
            "checkpoint_path": str(ckpt_p),
            "metadata_path": str(meta_p),
            "size_mb": round(ckpt_p.stat().st_size / (1024 ** 2), 3),
            "train_seconds": res["train_seconds"],
            "best_val_loss": res["best_val_loss"],
            "val_metrics": mh,
            "param_count": count_parameters(model),
        }
        seed_runs.append(run_info)
        if best_run is None or res["best_val_loss"] < best_run["best_val_loss"]:
            best_run = run_info

    assert best_run is not None
    # Benchmark single full-network window inference on selected device.
    b_cfg = p5_cfg["benchmarking"]
    x_one, _, _ = va_ds[0]
    x_one_t = x_one.unsqueeze(0).to(device)
    model_eval = GraphTemporalGRU(adj_norm, 6, max_h, int(best_params["hidden_size"]), int(best_params["num_layers"]), float(best_params["dropout"])).to(device).eval()
    def _infer_one():
        with torch.no_grad():
            _ = model_eval(x_one_t)
            if device.type == "mps":
                torch.mps.synchronize()
    bench = benchmark_callable(_infer_one, int(b_cfg["warmup_runs"]), int(b_cfg["n_repetitions"]))

    dl_summary = {
        "dataset": ds_name,
        "dataset_fingerprint": p2["fingerprint"],
        "device": str(device),
        "environment": capture_environment_metadata({"torch": torch.__version__}),
        "trials": trials,
        "best_params": best_params,
        "seed_runs": seed_runs,
        "best_run": best_run,
        "mean_mae": {
            str(h): round(float(np.mean([r["val_metrics"][str(h)]["mae"] for r in seed_runs])), 4)
            for h in horizons
        },
        "std_mae": {
            str(h): round(float(np.std([r["val_metrics"][str(h)]["mae"] for r in seed_runs])), 4)
            for h in horizons
        },
        "benchmark_dl": {
            "model": "graph_temporal_p5",
            "device": str(device),
            "feature_build_median_ms": 0.0,
            "model_only_median_ms": bench["median_ms"],
            "full_network_median_ms": bench["median_ms"],
            "full_network_p95_ms": bench["p95_ms"],
            "model_size_mb": best_run["size_mb"],
            "train_seconds": round(float(np.mean([r["train_seconds"] for r in seed_runs])), 2),
            "peak_rss_mb": bench["peak_rss_mb"],
        },
    }
    (reports_dir / "dl_validation_summary.json").write_text(json.dumps(dl_summary, indent=2), encoding="utf-8")
    return dl_summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    out = run_phase5_dl()
    print("Phase 5 DL validation complete. Best params:", out["best_params"])
